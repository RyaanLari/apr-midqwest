"""Execute the frozen EVAL-001 real-model packed-attention validation."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "language_model_check"))

import torch
import transformers

from acquire import REVISION, identity, write_json
from evaluate import load_documents, read_json
from qrkd import language_eval
from qrkd.language_model_eval import row_logits, score_plan


MODULE = Path(__file__).resolve().parent
PROTOCOL = MODULE / "protocol_fp64.json"
PRIOR_PROTOCOL = MODULE.parent / "language_model_check" / "protocol.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def diff(left, right):
    return (left - right).abs().max().item()


def score(row, logits):
    """Independent batched FP64 PyTorch loss on the once-shifted owned targets."""
    positions = [position for position, key in enumerate(row.target_keys) if key is not None]
    targets = torch.tensor([row.input_ids[position] for position in positions], dtype=torch.long)
    losses = torch.nn.functional.cross_entropy(
        logits[[position - 1 for position in positions]].double(), targets, reduction="none",
    ).tolist()
    return {row.target_keys[position]: loss for position, loss in zip(positions, losses)}


def by_segment(row):
    groups = defaultdict(list)
    for position, segment in enumerate(row.segment_ids):
        if segment is not None:
            groups[segment].append(position)
    windows = []
    for positions in groups.values():
        documents = {row.target_keys[index][0] for index in positions if row.target_keys[index] is not None}
        require(len(documents) == 1, "Each chosen window must own one document's targets")
        windows.append((next(iter(documents)), positions))
    return windows


def choose_cross_document_row(rows):
    for index, row in enumerate(rows):
        windows = by_segment(row)
        for left, right in zip(windows, windows[1:]):
            if left[0] != right[0]:
                return index, left, right
    raise ValueError("The frozen fixture has no adjacent windows from different documents")


def mutate(row, indices, offset, vocabulary):
    ids = list(row.input_ids)
    for index in indices:
        ids[index] = (ids[index] + offset) % vocabulary
    return replace(row, input_ids=tuple(ids))


def native_logits(model, row, *, matrix=False):
    """Probe public GPT-2; 2D is a deliberately incomplete packed mask."""
    if matrix:
        mask = torch.tensor([row.attention_allowed()], dtype=torch.long)
    else:
        mask = torch.tensor([[item is not None for item in row.segment_ids]], dtype=torch.long)
    return model(
        input_ids=torch.tensor([row.input_ids], dtype=torch.long),
        attention_mask=mask,
        position_ids=torch.tensor([row.position_ids], dtype=torch.long),
        use_cache=False, return_dict=True,
    ).logits[0]


def perturbations(model, rows, packed, vocabulary, protocol):
    tolerance = protocol["correct_max_abs_active_logit_and_token_nll_delta"]
    logit_floor = protocol["wrong_mask_min_abs_logit_delta"]
    nll_floor = protocol["wrong_mask_min_abs_nll_delta"]
    row_index, (previous_document, previous), (later_document, later) = choose_cross_document_row(rows)
    row, reference = rows[row_index], packed[row_index]
    neighbor = mutate(row, previous, 1907, vocabulary)
    future = mutate(row, [later[-1]], 3011, vocabulary)
    neighbor_packed = row_logits(model, neighbor, execution="packed")
    future_packed = row_logits(model, future, execution="packed")
    no_bleed = diff(reference[later], neighbor_packed[later])
    no_future = diff(reference[later[:-1]], future_packed[later[:-1]])
    changed_future_itself = diff(reference[later[-1]], future_packed[later[-1]])
    require(no_bleed <= tolerance, "Earlier document changed a later document's packed logits")
    require(no_future <= tolerance, "Future token changed earlier in-window logits")
    require(changed_future_itself >= logit_floor, "The future-token perturbation failed to change its own logits")

    pad_index = next(i for i, candidate in enumerate(rows) if None in candidate.segment_ids)
    pad_row = rows[pad_index]
    active = [i for i, segment in enumerate(pad_row.segment_ids) if segment is not None]
    padded = [i for i, segment in enumerate(pad_row.segment_ids) if segment is None]
    require(any(pad_row.input_ids[i] != 0 for i in padded), "Padding fixture must actually change token IDs")
    altered = replace(pad_row, input_ids=tuple(
        0 if segment is None else value for value, segment in zip(pad_row.input_ids, pad_row.segment_ids)
    ))
    changed_pad = row_logits(model, altered, execution="packed")
    no_pad = diff(packed[pad_index][active], changed_pad[active])
    require(no_pad <= tolerance, "Padding changed an active packed logit")
    require(torch.count_nonzero(changed_pad[padded]).item() == 0, "Padding outputs must remain zero")

    wrong = native_logits(model, row)
    wrong_neighbor = native_logits(model, neighbor)
    wrong_bleed = diff(wrong[later], wrong_neighbor[later])
    later_keys = {row.target_keys[index] for index in later if row.target_keys[index] is not None}
    good_nll, wrong_nll = score(row, reference), score(row, wrong)
    wrong_nll_delta = max(abs(good_nll[key] - wrong_nll[key]) for key in later_keys)
    require(wrong_bleed >= logit_floor, "The two-dimensional public mask must fail the neighbor control")
    require(wrong_nll_delta >= nll_floor, "The two-dimensional public mask must produce a measurable incorrect NLL")
    try:
        native_logits(model, row, matrix=True)
    except RuntimeError as error:
        matrix_failure = str(error)
        width = len(row.input_ids)
        require(str(width) in matrix_failure and str(width**2) in matrix_failure,
                "Unexpected top-level matrix mask error")
    else:
        raise ValueError("The pinned GPT-2 passed a query/key mask through its top-level interface")

    return {
        "cross_document_row": row_index, "earlier_document": previous_document, "later_document": later_document,
        "earlier_segment_positions": previous, "later_segment_positions": later,
        "later_logits_after_neighbor_mutation_max_delta": no_bleed,
        "earlier_logits_after_future_mutation_max_delta": no_future,
        "mutated_future_position_max_delta": changed_future_itself,
        "padding_row": pad_index, "masked_padding_ids_changed": len(padded), "active_logits_after_pad_mutation_max_delta": no_pad,
        "wrong_public_2d_mask_neighbor_max_delta": wrong_bleed,
        "wrong_public_2d_mask_owned_nll_max_delta": wrong_nll_delta,
        "public_3d_query_key_mask_failure": matrix_failure,
    }


def check_split(model, options, split, documents, tokens, tokenizer_id):
    audit = language_eval.audit_corpus("EVAL-001 six authentic excerpts", options["prepared_language_manifest_sha256"], documents)
    plan = language_eval.make_plan(
        audit, split, tokenizer_id, {doc.document_id: tokens[doc.document_id] for doc in documents},
        **{key: options[key] for key in ("context_tokens", "stride", "row_tokens", "pack", "add_bos", "add_eos")},
    )
    tolerance = options["correct_max_abs_active_logit_and_token_nll_delta"]
    start = time.perf_counter()
    packed = [row_logits(model, row, execution="packed") for row in plan.rows]
    packed_time = time.perf_counter() - start
    start = time.perf_counter()
    segmented = [row_logits(model, row, execution="segmented") for row in plan.rows]
    segmented_time = time.perf_counter() - start
    logit_error, nll_error = 0.0, 0.0
    max_logit_location = None
    packed_nll = {}
    row_records = []
    for index, (row, packed_logits, isolated_logits) in enumerate(zip(plan.rows, packed, segmented)):
        active = [i for i, segment in enumerate(row.segment_ids) if segment is not None]
        absolute_deltas = (packed_logits[active] - isolated_logits[active]).abs()
        current_logit_error = absolute_deltas.max().item()
        if max_logit_location is None or current_logit_error > logit_error:
            local, vocabulary_id = divmod(absolute_deltas.argmax().item(), tokenizer_id.vocabulary_size)
            position = active[local]
            max_logit_location = {
                "packed_row": index, "absolute_position": position,
                "local_position": row.position_ids[position], "segment": row.segment_ids[position],
                "vocabulary_id": vocabulary_id,
                "packed_logit": packed_logits[position, vocabulary_id].item(),
                "segmented_logit": isolated_logits[position, vocabulary_id].item(),
            }
            logit_error = current_logit_error
        expected, actual = score(row, isolated_logits), score(row, packed_logits)
        require(expected.keys() == actual.keys() and not (packed_nll.keys() & actual.keys()),
                "Packed targets have differing or repeated identities")
        packed_nll.update(actual)
        current_nll_error = max(abs(expected[key] - actual[key]) for key in actual)
        nll_error = max(nll_error, current_nll_error)
        row_records.append({"row": index, "windows": by_segment(row), "active_tokens": len(active),
                            "scored_targets": len(actual), "max_active_logit_abs_error": current_logit_error,
                            "max_token_nll_abs_error": current_nll_error})
    require(logit_error <= tolerance and nll_error <= tolerance,
            f"Packed comparison exceeded {tolerance}: logits={logit_error}, NLL={nll_error}, location={max_logit_location}")
    count = len(packed_nll)
    require(count == options["expected_targets"][split] and set(packed_nll) == set(plan.expected_targets),
            "Incorrect exact-once overlap coverage")
    packed_summary = score_plan(model, plan, execution="packed")
    segmented_summary = score_plan(model, plan, execution="segmented")
    require(count == packed_summary.valid_tokens == segmented_summary.valid_tokens, "Model interface count mismatch")
    require(abs(packed_summary.total_nll - math.fsum(packed_nll.values())) <= tolerance * count
            and abs(packed_summary.total_nll - segmented_summary.total_nll) <= tolerance * count,
            "Model interface NLL mismatch")
    return {
        "plan_sha256": plan.manifest["plan_sha256"], "packed_rows": len(plan.rows), "rows": row_records,
        "packed_summary": asdict(packed_summary), "segmented_summary": asdict(segmented_summary),
        "max_active_logit_abs_error": logit_error, "max_active_logit_location": max_logit_location,
        "max_token_nll_abs_error": nll_error,
        "perturbations": perturbations(model, plan.rows, packed, tokenizer_id.vocabulary_size, options),
        "per_mode_forward_wall_seconds": {"packed": packed_time, "segmented": segmented_time},
    }


def run(args, record):
    options = read_json(PROTOCOL)
    torch.set_num_threads(options["cpu_threads"])
    torch.set_num_interop_threads(1)
    require(identity(args.acquisition / "acquisition.json")["sha256"] == options["checkpoint_acquisition_sha256"],
            "Acquisition manifest digest mismatch")
    require(identity(args.language_artifact / "manifest.json")["sha256"] == options["prepared_language_manifest_sha256"],
            "Dataset manifest digest mismatch")
    model_dir = args.acquisition / "model"
    acquisition = read_json(args.acquisition / "acquisition.json")
    for name, value in acquisition["files"].items():
        require(identity(model_dir / name) == value, f"Checkpoint file digest mismatch: {name}")
    require(acquisition["revision"] == REVISION
            and acquisition["files"]["model.safetensors"]["sha256"] == options["checkpoint_weight_sha256"],
            "Checkpoint revision or weight digest mismatch")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_fast=True, add_prefix_space=False,
    )
    tokenizer.model_max_length = 1_000_000
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=getattr(torch, options["model_dtype"]), attn_implementation="eager",
    ).eval()
    require(next(model.parameters()).device.type == "cpu", "This run is allocated CPU only")
    record["environment"] = {
        "python": sys.version, "interpreter": sys.executable, "torch": torch.__version__,
        "transformers": transformers.__version__, "platform": platform.platform(),
        "model_dtype": str(next(model.parameters()).dtype), "evaluator_source": identity(Path(language_eval.__file__)),
        "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "hf_gpt2_source": identity(Path(inspect.getsourcefile(type(model.transformer)))),
    }
    record["model"] = {"revision": REVISION, "num_parameters": model.num_parameters(),
                       "checkpoint_sha256": options["checkpoint_weight_sha256"]}
    tokenizer_id = language_eval.TokenizerIdentity(
        "openai-community/gpt2", REVISION, len(tokenizer),
        tuple((name, acquisition["files"][name]["sha256"]) for name in
              ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")),
        bos_id=tokenizer.bos_token_id, eos_id=tokenizer.eos_token_id, pad_id=tokenizer.eos_token_id,
    )
    documents, tokens, selection = load_documents(args.language_artifact, tokenizer, read_json(PRIOR_PROTOCOL), language_eval)
    record["selection"] = selection
    record["splits"] = {}
    with torch.inference_mode():
        for split, docs in documents.items():
            result = check_split(model, options, split, docs, tokens, tokenizer_id)
            record["splits"][split] = result
            print(split, result["packed_summary"], "max logit delta", result["max_active_logit_abs_error"],
                  "wrong mask neighbor delta", result["perturbations"]["wrong_public_2d_mask_neighbor_max_delta"],
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--language-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    record = {
        "task_id": "EVAL-001", "question_id": "A04", "run_id": args.output.name,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_status": subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() or None,
        "protocol": identity(PROTOCOL), "excerpt_config": identity(PRIOR_PROTOCOL),
        "started_at": datetime.now(timezone.utc).isoformat(), "process_id": os.getpid(),
        "command": sys.orig_argv, "holdout_access": False, "status": "failed",
    }
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        run(args, record)
        record["status"] = "passed"
    except Exception as error:
        record["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record.update(finished_at=datetime.now(timezone.utc).isoformat(),
                      wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu)
        write_json(args.output / "packed_evaluation.json", record)


if __name__ == "__main__":
    main()
