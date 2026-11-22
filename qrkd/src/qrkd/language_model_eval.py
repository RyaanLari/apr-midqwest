"""Model-facing inference for the SPEC-002 causal language evaluation protocol."""

from itertools import groupby
from typing import Literal

import torch
from torch import Tensor, nn

from .language_eval import EvaluationPlan, NLLSummary, PackedRow, score_row, summarize


Execution = Literal["segmented", "packed"]
_PACKED_TRANSFORMERS_VERSION = "4.51.3"


def _segments(row: PackedRow):
    start = 0
    for segment, group in groupby(row.segment_ids):
        end = start + sum(1 for _ in group)
        if segment is not None:
            yield slice(start, end)
        start = end


def _segmented_logits(model: nn.Module, row: PackedRow, weight: Tensor, vocabulary: int) -> Tensor:
    # Segment boundaries, including overlapping windows of one document, are
    # enforced by construction. No document's tokens enter any other forward.
    result = weight.new_zeros((len(row.input_ids), vocabulary))
    for window in _segments(row):
        tokens = torch.tensor([row.input_ids[window]], dtype=torch.long, device=weight.device)
        positions = torch.tensor([row.position_ids[window]], dtype=torch.long, device=weight.device)
        logits = model(
            input_ids=tokens, attention_mask=torch.ones_like(tokens), position_ids=positions,
            use_cache=False, return_dict=True,
        ).logits
        if logits.shape != (1, tokens.shape[1], vocabulary):
            raise ValueError("Model did not return one unshifted vocabulary logit row per token")
        result[window] = logits[0]
    return result


def _check_packed_backend(model: nn.Module, weight: Tensor, width: int) -> None:
    import transformers
    from transformers import GPT2LMHeadModel

    if transformers.__version__ != _PACKED_TRANSFORMERS_VERSION or type(model) is not GPT2LMHeadModel:
        raise ValueError(f"Packed execution requires stock GPT2LMHeadModel from Transformers {_PACKED_TRANSFORMERS_VERSION}")
    if model.config._attn_implementation != "eager" or model.config.add_cross_attention:
        raise ValueError("Packed execution requires GPT-2 eager self-attention only")
    device = weight.device
    if device.type != "cpu" or weight.dtype != torch.float64 or torch.is_autocast_enabled("cpu"):
        raise ValueError("Packed execution requires CPU FP64 with autocast disabled; segmented mode is available")
    if model.model_parallel or any(
        parameter.device != device or parameter.dtype != torch.float64 for parameter in model.parameters()
    ):
        raise ValueError("Packed execution requires a single-device FP64 GPT-2")
    if width > model.config.max_position_embeddings:
        raise ValueError("Packed row width exceeds the GPT-2 causal attention buffer")


def _packed_logits(model: nn.Module, row: PackedRow, weight: Tensor) -> Tensor:
    device = weight.device
    _check_packed_backend(model, weight, len(row.input_ids))
    segments = torch.tensor(
        [segment if segment is not None else -1 for segment in row.segment_ids],
        dtype=torch.long, device=device,
    )
    active = segments >= 0
    same_segment = segments[:, None] == segments[None, :]
    allowed = (same_segment & active[:, None] & active[None, :]).tril()
    # A masked query gets a private, zero-state sink to keep softmax finite.
    # Its state is erased at every layer and its key is invisible to live queries.
    allowed |= torch.diag(~active)
    bias = weight.new_zeros(allowed.shape).masked_fill(~allowed, float("-inf"))[None, None, :, :]
    ids = torch.tensor([row.input_ids], dtype=torch.long, device=device).masked_fill(~active[None, :], 0)
    positions = torch.tensor([row.position_ids], dtype=torch.long, device=device)
    erase_padding = ~active[None, :, None]
    transformer = model.transformer
    hidden = transformer.drop(transformer.wte(ids) + transformer.wpe(positions))
    hidden = hidden.masked_fill(erase_padding, 0)
    # HF GPT2Model.forward flattens incoming attention masks. The pinned stock
    # GPT2Block.forward keeps this broadcastable additive query-by-key mask.
    for block in transformer.h:
        hidden = block(hidden, attention_mask=bias, use_cache=False, output_attentions=False)[0]
        hidden = hidden.masked_fill(erase_padding, 0)
    logits = model.lm_head(transformer.ln_f(hidden))
    return logits.masked_fill(erase_padding, 0)[0]


@torch.inference_mode()
def row_logits(model: nn.Module, row: PackedRow, *, execution: Execution = "segmented") -> Tensor:
    """Return unshifted [row width, vocabulary] logits with zero padded slots.

    The caller must put the model in eval mode. Segmented mode uses the model's
    public GPT-2-style forward. Packed mode is scoped to CPU float64 stock
    eager GPT-2 and never falls back to segmented mode.
    """
    if model.training:
        raise ValueError("Call model.eval() before evaluation")
    weight = model.get_input_embeddings().weight
    if execution == "segmented":
        return _segmented_logits(model, row, weight, model.config.vocab_size)
    if execution == "packed":
        return _packed_logits(model, row, weight)
    raise ValueError(f"Unknown model evaluation execution: {execution}")


def score_plan(model: nn.Module, plan: EvaluationPlan, *, execution: Execution = "segmented") -> NLLSummary:
    """Run the model and aggregate exactly-once, token-weighted SPEC-002 NLL."""

    def batches():
        for row in plan.rows:
            logits = row_logits(model, row, execution=execution)
            prediction_indices = [predictor for predictor, _ in row.prediction_indices()]
            scored = [()] * len(row.input_ids)
            for index, values in zip(prediction_indices, logits[prediction_indices].tolist()):
                scored[index] = values
            yield score_row(row, scored, model.config.vocab_size)

    return summarize(batches(), plan.expected_targets)
