"""Registered causal window selection and independent CPU GPT-2 checkpoint scoring."""

from dataclasses import asdict, dataclass
import math

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from qrkd.cli import sha256
from qrkd.comparative_design import digest
from qrkd.comparative_language import windows_for
from qrkd.language_eval import TokenLoss, summarize
from qrkd.language_training import collate
from qrkd.training import model_digest

from release import groups_for


@dataclass(frozen=True)
class ScoringPlan:
    windows: tuple
    owners: tuple
    tokens: dict
    complete_documents: tuple


def load_student(checkpoint, archive_sha256, *, vocabulary_size, tensor_sha256=None):
    file_sha256 = sha256(checkpoint)
    if archive_sha256 != file_sha256:
        raise ValueError("Archived checkpoint bytes differ from the registered value")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    architecture = saved["identity"]["architecture"]
    if architecture.get("model_type") != "gpt2" or architecture.get("vocab_size") != vocabulary_size:
        raise ValueError("Checkpoint architecture or tokenizer vocabulary differs")
    config = GPT2Config.from_dict(architecture)
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        model = GPT2LMHeadModel(config).eval()
    model.load_state_dict(saved["student"], strict=True)
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Scorer requires FP32 native model parameters entirely on CPU")
    state_sha256 = model_digest(model)
    if tensor_sha256 is not None and state_sha256 != tensor_sha256:
        raise ValueError("Reloaded model tensors differ from the terminal GPU receipt")
    return model, {"archive_sha256": file_sha256, "tensors_sha256": state_sha256,
                   "identity": saved["identity"], "checkpoint_step": saved["step"]}


def encode_doc(tokenizer, document):
    return tuple(tokenizer.encode(document.text, add_special_tokens=False).ids)


def window_id(window):
    return window.start, window.end, window.first_target


def generated_request(records, tokenizer, subset, recipe):
    groups = groups_for(records)
    salt = subset["whole_document_ranking_salt"]
    ranked = sorted((group for group, members in groups.items() if len(members) == 1),
                    key=lambda group: (digest([salt, group]), group))
    whole = subset["num_complete_development_documents"]
    if len(ranked) < whole + 1:
        raise ValueError("Insufficient independently released source groups for the registered audit")
    request = [{"source_group": group,
                "documents": [{"document_id": groups[group][0], "windows": "all"}]} for group in ranked[:whole]]
    for group in ranked[whole:]:
        doc = groups[group][0]
        options = list(windows_for(doc, encode_doc(tokenizer, records[doc]), 0, recipe["context"], recipe["stride"]))
        if len(options) >= 2:
            request.append({"source_group": group,
                            "documents": [{"document_id": doc, "windows": [
                                list(window_id(options[-1])), list(window_id(options[0]))]}]})
            return request
    raise ValueError("Need two distinct eligible windows in a remaining audit group")


def make_scoring_plan(records, tokenizer, request, recipe, *, vocabulary_size):
    """Resolve an ordered subset of authenticated whole groups and exact causal windows."""
    if not 1 <= recipe["stride"] < recipe["context"] or recipe["add_bos"] or recipe["add_eos"]:
        raise ValueError("A valid causal stride and the registered no-special-token policy are required")
    groups = groups_for(records)
    all_windows, owners, tokens, complete_docs = [], [], {}, []
    visited_groups = set()
    for group_entry in request:
        group = group_entry["source_group"]
        if group not in groups or group in visited_groups:
            raise ValueError("Missing or duplicate registered source group")
        visited_groups.add(group)
        demands = group_entry["documents"]
        doc_ids = [item["document_id"] for item in demands]
        if len(doc_ids) != len(set(doc_ids)) or set(doc_ids) != set(groups[group]):
            raise ValueError("Selection must enumerate each released physical document in the source group once")
        for item in demands:
            doc = item["document_id"]
            encoded = encode_doc(tokenizer, records[doc])
            if not all(type(token) is int and 0 <= token < vocabulary_size for token in encoded):
                raise ValueError(f"Invalid GPT-2 vocabulary ID in {doc}")
            tokens[doc] = encoded
            available = list(windows_for(doc, encoded, 0, recipe["context"], recipe["stride"]))
            by_id = {window_id(w): w for w in available}
            requested = item["windows"]
            if requested == "all":
                selected = available
                complete_docs.append(doc)
            else:
                if not isinstance(requested, list) or not requested:
                    raise ValueError("Expected all windows or an explicit nonempty ordered window selection")
                if any(not isinstance(key, list) or len(key) != 3 or any(type(i) is not int for i in key) for key in requested):
                    raise ValueError("Each registered window needs three integral ownership coordinates")
                keys = [tuple(key) for key in requested]
                if any(key not in by_id for key in keys) or len(set(keys)) != len(keys):
                    raise ValueError("Missing, duplicated or overlapping causal ownership selection")
                selected = [by_id[key] for key in keys]
            all_windows.extend(selected)
            owners.extend((doc, position) for w in selected for position in range(w.first_target, w.end))
    if not owners or len(set(owners)) != len(owners):
        raise ValueError("Scoring selection has an empty or duplicated target owner")
    return ScoringPlan(tuple(all_windows), tuple(owners), tokens, tuple(complete_docs))


def _reduce(plan, rows, token_nll):
    summary = summarize((tuple(TokenLoss(key, value) for key, value in token_nll.items()),), plan.owners)
    by_doc = {document: [] for document in plan.tokens}
    for rec in rows:
        by_doc.setdefault(rec["document_id"], []).append(rec)
    documents = []
    for doc, parts in by_doc.items():
        count = sum(r["owned_tokens"] for r in parts)
        total = math.fsum(r["nll_sum"] for r in parts)
        documents.append({"document_id": doc, "owned_tokens": count,
                          "nll_sum": total, "mean_nll": total / count if count else None})
    return {**asdict(summary), "owners_sha256": digest(plan.owners), "windows": rows, "documents": documents,
            "ordered_windows_sha256": digest([(w.document_id, *window_id(w)) for w in plan.windows])}


def _record_window(window, values, out_rows, out_tokens):
    if len(values) != window.owned:
        raise ArithmeticError("Observed logit row count differs from declared owned targets")
    out_rows.append({"document_id": window.document_id, "window": list(window_id(window)),
                     "owned_tokens": len(values), "nll_sum": math.fsum(values)})
    for absolute, value in zip(range(window.first_target, window.end), values):
        key = window.document_id, absolute
        if key in out_tokens:
            raise ValueError("Duplicated owner during scoring")
        out_tokens[key] = value


@torch.inference_mode()
def score_batched(model, plan, *, pad, head_tile, batch_rows):
    """Use the proven right-padding causal shift with independently owned rows."""
    rows, losses, probes = [], {}, {}
    for start in range(0, len(plan.windows), batch_rows):
        batch = plan.windows[start:start+batch_rows]
        ids, attention, scored = collate(batch, pad, torch.device("cpu"))
        hidden = model.transformer(input_ids=ids, attention_mask=attention, use_cache=False,
                                   return_dict=True).last_hidden_state
        predictors, targets = hidden[:, :-1][scored], ids[:, 1:][scored]
        boundaries = {}
        cursor = 0
        for w in batch:
            boundaries[cursor] = (w.document_id, w.first_target)
            cursor += w.owned
        values = []
        for begin in range(0, len(targets), head_tile):
            end = min(begin+head_tile, len(targets))
            logits = model.lm_head(predictors[begin:end])
            if logits.shape != (end-begin, model.config.vocab_size):
                raise ValueError("Scoring requires the full native model vocabulary")
            for offset in range(begin, end):
                if offset in boundaries:
                    probes[boundaries[offset]] = logits[offset-begin].clone()
            precise = logits.double()
            losses_here = torch.logsumexp(precise, dim=-1) - precise.gather(
                1, targets[begin:end].unsqueeze(1)).squeeze(1)
            values.extend(losses_here.tolist())
        cursor = 0
        for w in batch:
            _record_window(w, values[cursor:cursor+w.owned], rows, losses)
            cursor += w.owned
        if cursor != len(values):
            raise ArithmeticError("Unowned prediction entered the scored window batch")
    return _reduce(plan, rows, losses), losses, probes


def _oracle_intervals(length, context, stride):
    """Derive first ownership from the growth of the already covered target set."""
    frontier = 1
    end = min(length, context)
    intervals = {}
    while frontier < end:
        start = max(0, end - context)
        offsets = tuple(range(frontier, end))
        if offsets[-1] >= length or offsets[0] - 1 < start:
            raise ArithmeticError("Independent causal context has a missing predecessor")
        intervals[(start, end, frontier)] = offsets
        frontier = end
        end = min(length, end + stride)
    if sum(map(len, intervals.values())) != max(0, length-1):
        raise ArithmeticError("Independent ownership intervals do not exhaust the document")
    return intervals


@torch.inference_mode()
def score_oracle(model, plan, recipe):
    """Reconstruct each isolated window and use the public unpadded causal model."""
    rows, losses, probes = [], {}, {}
    all_intervals = {doc: _oracle_intervals(len(tokens), recipe["context"], recipe["stride"])
                     for doc, tokens in plan.tokens.items()}
    for w in plan.windows:
        tokens = plan.tokens[w.document_id]
        key = window_id(w)
        offsets = all_intervals[w.document_id].get(key)
        if offsets is None or tuple(tokens[w.start:w.end]) != w.ids:
            raise ValueError("Independent window reconstruction differs from the registered model input")
        row = torch.tensor([tokens[w.start:w.end]], dtype=torch.long)
        positions = torch.arange(row.shape[1], dtype=torch.long).unsqueeze(0)
        dense = model(input_ids=row, attention_mask=torch.ones_like(row), position_ids=positions,
                      use_cache=False, return_dict=True).logits
        if dense.shape != (1, row.shape[1], model.config.vocab_size):
            raise ValueError("Independent oracle requires complete unshifted vocabulary logits")
        predictor_positions = torch.tensor([i-w.start-1 for i in offsets], dtype=torch.long)
        labels = torch.tensor([tokens[i] for i in offsets], dtype=torch.long)
        probes[(w.document_id, offsets[0])] = dense[0, predictor_positions[0]].clone()
        by_target = torch.nn.functional.cross_entropy(dense[0, predictor_positions].double(), labels, reduction="none")
        _record_window(w, by_target.tolist(), rows, losses)
    return _reduce(plan, rows, losses), losses, probes


def compare_oracle(batched, isolated, thresholds):
    first, raw_a, logits_a = batched
    second, raw_b, logits_b = isolated
    if tuple(raw_a) != tuple(raw_b) or tuple(logits_a) != tuple(logits_b):
        raise ValueError("Independent engine and oracle scored a different ordered owner set")
    nll_error = max(abs(raw_a[key]-raw_b[key]) for key in raw_a)
    logit_error = max((logits_a[key]-logits_b[key]).abs().max().item() for key in logits_a)
    return {
        "max_abs_token_nll": nll_error, "max_abs_sampled_full_vocab_logit": logit_error,
        "sampled_predictors": len(logits_a), "exact_vocabulary_columns_each": next(iter(logits_a.values())).numel(),
        "absolute_token_weighted_mean_nll_difference": abs(first["mean_nll"]-second["mean_nll"]),
        "passes": (nll_error <= thresholds["cpu_vs_isolated_max_abs_per_token_nll"] and
                   logit_error <= thresholds["cpu_vs_isolated_sampled_full_vocab_max_abs_logit"]),
    }
