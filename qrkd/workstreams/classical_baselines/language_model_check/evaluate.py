"""Check the frozen language evaluator with offline real GPT-2 CPU logits."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import unicodedata


os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
LANGUAGE_SOURCES = Path(__file__).resolve().parents[1] / "language_sources"
sys.path.insert(0, str(LANGUAGE_SOURCES))
from sources import iter_documents
from crosscheck import frozen_evaluator
from acquire import REVISION, identity, write_json


PROTOCOL = Path(__file__).with_name("protocol.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_documents(language, tokenizer, protocol, evaluator):
    spec_docs, excerpt_tokens, records = defaultdict(list), {}, []
    for case in protocol["cases"]:
        doc = next(
            record for record in iter_documents(language, case["corpus"], case["split"])
            if record["document_id"] == case["document_id"]
        )
        text = unicodedata.normalize("NFC", doc["text"].replace("\r\n", "\n").replace("\r", "\n"))
        require(text == evaluator.canonical_text(doc["text"]), "Text canonicalization discrepancy")
        tokens = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        length = case["first_tokens"]
        require(len(tokens) >= length, "Frozen excerpt exceeds the pinned document")
        document_id = doc["document_id"]
        excerpt_tokens[document_id] = tokens[:length]
        spec_docs[doc["split"]].append(evaluator.SourceDocument(**doc))
        records.append({**case, "selected_ids": tokens[:length], "document_token_count": len(tokens)})
    return spec_docs, excerpt_tokens, records


def planned_scores(torch, model, evaluator, plan, vocabulary, replacement_pad_id=None):
    losses = []
    for row in plan.rows:
        ids = list(row.input_ids)
        if replacement_pad_id is not None:
            ids = [replacement_pad_id if segment is None else value
                   for value, segment in zip(ids, row.segment_ids)]
        require({segment for segment in row.segment_ids if segment is not None} == {0},
                "This GPT-2 adapter only supports isolated segments")
        input_ids = torch.tensor([ids], dtype=torch.long)
        mask = torch.tensor([[segment is not None for segment in row.segment_ids]], dtype=torch.long)
        positions = torch.tensor([row.position_ids], dtype=torch.long)
        logits = model(input_ids, attention_mask=mask, position_ids=positions, use_cache=False).logits[0]
        losses.append(evaluator.score_row(row, logits.tolist(), vocabulary))
    summary = evaluator.summarize(reversed(losses), plan.expected_targets)
    return summary, {loss.key: loss.nll for row in losses for loss in row}


def target_windows(length, context, stride):
    """Independent arithmetic target ownership. Group offsets by calculated window."""
    by_window = defaultdict(list)
    for target in range(1, length):
        quota = 0 if target < context else 1 + (target - context) // stride
        end = min(length, context + quota * stride)
        by_window[max(0, end - context), end].append(target)
    return by_window


def reference_scores(torch, model, document_tokens, context, stride, tolerance):
    from torch.nn import functional as F

    token_losses, windows = {}, []
    for document_id, tokens in sorted(document_tokens.items()):
        for (start, end), targets in target_windows(len(tokens), context, stride).items():
            ids = torch.tensor([tokens[start:end]], dtype=torch.long)
            labels = torch.full_like(ids, -100)
            for target in targets:
                labels[0, target - start] = tokens[target]
            output = model(ids, labels=labels, use_cache=False)
            shifted = F.cross_entropy(
                output.logits[:, :-1, :].double().transpose(1, 2),
                labels[:, 1:],
                ignore_index=-100,
                reduction="none",
            )[0]
            valid = int((labels[:, 1:] != -100).sum().item())
            require(valid == len(targets), "Independent valid-label cardinality differs")
            expected_mean = shifted.sum().item() / valid
            mean_error = abs(output.loss.item() - expected_mean)
            require(mean_error <= tolerance, "HF shifted loss disagrees with the direct Torch reference")
            for offset in targets:
                key = (document_id, offset)
                require(key not in token_losses, "Reference attempted to score the same target twice")
                token_losses[key] = shifted[offset - start - 1].item()
            windows.append({"document_id": document_id, "start": start, "end_exclusive": end,
                            "owned_offsets": targets, "unmasked_adjacent_targets": end - start - 1,
                            "hf_mean_nll": output.loss.item(), "torch_mean_nll": expected_mean,
                            "hf_torch_mean_absolute_error": mean_error})
    count = len(token_losses)
    nll = math.fsum(token_losses.values())
    return {"valid_tokens": count, "total_nll": nll, "mean_nll": nll / count,
            "perplexity": math.exp(nll / count)}, token_losses, windows


def check_split(torch, model, evaluator, tokenizer_id, options, split, documents, tokens):
    audit = evaluator.audit_corpus(
        "SPEC-002 pinned authentic train/dev excerpts", options["prepared_language_manifest_sha256"], documents,
    )
    document_tokens = {document.document_id: tokens[document.document_id] for document in documents}
    plan = evaluator.make_plan(
        audit, split, tokenizer_id, document_tokens,
        **{key: options[key] for key in
           ("context_tokens", "stride", "row_tokens", "pack", "add_bos", "add_eos")},
    )
    require(any(None in row.segment_ids for row in plan.rows), "No padded rows in a padding fixture")
    tolerance = options["absolute_token_and_batch_mean_error_tolerance"]
    initialized = time.perf_counter()
    expected, independent, windows = reference_scores(
        torch, model, document_tokens, options["context_tokens"], options["stride"], tolerance,
    )
    reference_sec = time.perf_counter() - initialized
    initialized = time.perf_counter()
    observed, spec = planned_scores(torch, model, evaluator, plan, tokenizer_id.vocabulary_size)
    protocol_sec = time.perf_counter() - initialized
    initialized = time.perf_counter()
    pad_id = (tokenizer_id.pad_id + 1) % tokenizer_id.vocabulary_size
    _, changed_pad = planned_scores(torch, model, evaluator, plan, tokenizer_id.vocabulary_size, pad_id)
    pad_recheck_sec = time.perf_counter() - initialized
    require(independent.keys() == spec.keys() == changed_pad.keys(), "Target identities disagree")
    require(expected["valid_tokens"] == observed.valid_tokens == options["expected_scored_target_counts"][split],
            "The frozen number of unique targets disagrees")
    max_error = max(abs(spec[key] - independent[key]) for key in spec)
    pad_error = max(abs(spec[key] - changed_pad[key]) for key in spec)
    require(max_error <= tolerance, "A real-model per-token NLL differed beyond tolerance")
    require(pad_error <= tolerance, "Masked padding values changed real-model NLL")
    require(abs(observed.mean_nll - expected["mean_nll"]) <= tolerance, "Weighted mean NLL disagrees")
    naive_count = sum(window["unmasked_adjacent_targets"] for window in windows)
    require(naive_count > observed.valid_tokens, "Fixture must exercise repeated overlap candidates")
    token_records = [
        {"document_id": key[0], "offset": key[1], "id": document_tokens[key[0]][key[1]],
         "torch_nll": independent[key], "spec_nll": spec[key], "changed_pad_nll": changed_pad[key]}
        for key in sorted(spec)
    ]
    return {
        "reference": expected, "spec002": asdict(observed), "naive_unmasked_overlap_target_count": naive_count,
        "per_token_absolute_error_max": max_error, "changed_masked_pad_absolute_error_max": pad_error,
        "hf_torch_window_mean_absolute_error_max": max(w["hf_torch_mean_absolute_error"] for w in windows),
        "windows": windows, "token_losses": token_records, "plan_sha256": plan.manifest["plan_sha256"],
        "wall_seconds": {"reference": reference_sec, "spec002": protocol_sec,
                         "masked_pad_recheck": pad_recheck_sec},
    }


def run(options, result):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    protocol = read_json(PROTOCOL)
    acquisition = read_json(options.acquisition / "acquisition.json")
    require(acquisition["status"] == "verified" and acquisition["revision"] == REVISION,
            "Checkpoint acquisition is unverified or uses another revision")
    require(identity(options.language_artifact / "manifest.json")["sha256"]
            == protocol["prepared_language_manifest_sha256"], "Language manifest hash mismatch")
    model_path = options.acquisition / "model"
    for name, expected in acquisition["files"].items():
        require(identity(model_path / name) == expected, f"Checkpoint file digest mismatch: {name}")
    evaluator, revision, evaluator_sha = frozen_evaluator(protocol["evaluator_revision"])
    torch.set_num_threads(protocol["cpu_intraop_threads"])
    torch.set_num_interop_threads(protocol["cpu_interop_threads"])
    result.update(
        acquisition_sha256=identity(options.acquisition / "acquisition.json")["sha256"],
        checkpoint_files=acquisition["files"], corpus_manifest_sha256=protocol["prepared_language_manifest_sha256"],
        model_revision=REVISION, evaluation_commit=revision, evaluator_sha256=evaluator_sha,
        runtime={"python": sys.version, "torch": str(torch.__version__), "environment_path": sys.executable,
                 "transformers": version("transformers"), "safetensors": version("safetensors"),
                 "tokenizers": version("tokenizers"), "os": platform.platform(),
                 "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
                 "intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                 "device": "cpu", "attention_implementation": "eager"},
    )
    model_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, add_prefix_space=False, use_fast=True,
    )
    tokenizer.model_max_length = 1_000_000  # We encode whole documents and slice IDs before any forward.
    model, loading = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
    )
    legacy_buffers = {
        f"h.{layer}.attn.{name}" for layer in range(model.config.n_layer)
        for name in ("bias", "masked_bias")
    }
    unexpected = {key.removeprefix("transformer.") for key in loading.get("unexpected_keys", ())}
    require(not (unexpected - legacy_buffers)
            and not (set(loading.get("missing_keys", ())) - {"lm_head.weight"})
            and not any(loading.get(key) for key in ("mismatched_keys", "error_msgs")),
            f"Unexpected checkpoint parameter loading diagnostics: {loading}")
    require(model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr(),
            "GPT-2 input and output embedding weights must remain tied")
    require(next(model.parameters()).device.type == "cpu", "The task is assigned to CPU")
    model.eval()
    result["model_load_wall_seconds"] = time.perf_counter() - model_start
    tokenizer_id = evaluator.TokenizerIdentity(
        "openai-community/gpt2", REVISION, len(tokenizer),
        tuple((name, acquisition["files"][name]["sha256"]) for name in
              ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")),
        bos_id=tokenizer.bos_token_id, eos_id=tokenizer.eos_token_id, pad_id=tokenizer.eos_token_id,
    )
    require(tokenizer_id.vocabulary_size == model.config.vocab_size == 50_257, "Vocabulary mismatch")
    documents, tokens, records = load_documents(options.language_artifact, tokenizer, protocol, evaluator)
    result.update(tokens=records, parameters=model.num_parameters(), loading_diagnostics=loading, splits={})
    with torch.inference_mode():
        for split, split_docs in documents.items():
            result["splits"][split] = check_split(torch, model, evaluator, tokenizer_id, protocol, split, split_docs, tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--language-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    result = {"task_id": "SPEC-002", "question_id": "A04",
              "run_id": args.output.name, "code_commit": git("rev-parse", "HEAD"),
              "dirty_status": git("status", "--porcelain") or None, "pid": os.getpid(),
              "protocol": identity(PROTOCOL), "started_at": started, "command": sys.orig_argv,
              "holdout_accessed": False, "model_training": False, "status": "failed"}
    try:
        run(args, result)
        result["status"] = "passed"
    except Exception as error:
        result["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["elapsed_wall_seconds"] = time.perf_counter() - wall_start
        result["process_cpu_seconds"] = time.process_time() - cpu_start
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output / "evaluation.json", result)
    for split, scores in result["splits"].items():
        print(split, scores["spec002"], "maximum per-token absolute NLL error", scores["per_token_absolute_error_max"])


if __name__ == "__main__":
    main()
