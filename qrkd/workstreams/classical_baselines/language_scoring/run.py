"""Select, audit or score released language development windows on CPU only."""

import argparse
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

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tokenizers import Tokenizer

from qrkd.cli import sha256
from qrkd.comparative_design import digest
from qrkd.comparative_vision import bind_cpu, write_json

from release import CORPORA, groups_for, load_release, load_sources, read_json
from scorer import compare_oracle, generated_request, load_student, make_scoring_plan, score_batched, score_oracle


def clock():
    return datetime.now(timezone.utc).isoformat()


def load_tokenizer(project, protocol):
    spec = protocol["tokenizer"]
    path = project / spec["canonical_directory"] / "tokenizer.json"
    if sha256(path) != spec["tokenizer_json_sha256"]:
        raise ValueError("Tokenizer bytes differ from the registered public GPT-2 identity")
    tokenizer = Tokenizer.from_file(str(path))
    size = tokenizer.get_vocab_size(with_added_tokens=True)
    if size != protocol["scoring"]["vocabulary_size"]:
        raise ValueError("Released tokenizer vocabulary differs from protocol")
    return tokenizer, size


def software(runtime):
    files = [HERE / name for name in ("run.py", "release.py", "scorer.py")]
    files.extend(ROOT / "src/qrkd" / name for name in ("language_eval.py", "language_training.py",
                                                        "comparative_language.py", "training.py"))
    return {**runtime, "python": sys.executable, "python_version": platform.python_version(),
            "platform": platform.platform(), "transformers": version("transformers"),
            "tokenizers": version("tokenizers"), "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
            "file_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}}


def make_request(release, records, tokenizer, size, protocol, lane, selection=None):
    if selection is None:
        selection = generated_request(records, tokenizer, protocol["subset"], protocol["window_recipe"])
    plan = make_scoring_plan(records, tokenizer, selection, protocol["window_recipe"], vocabulary_size=size)
    return {"corpus": release.corpus, "lane": lane, "release_manifest_sha256": release.manifest_sha256,
            "lane_source_sha256": release.files[lane], "window_recipe": protocol["window_recipe"],
            "documents": selection, "expected_owned_targets": len(plan.owners),
            "exact_ordered_owner_sha256": digest(plan.owners), "selected_windows": len(plan.windows)}


def verify_request(release, records, tokenizer, size, request, protocol, lane):
    if (request["corpus"] != release.corpus or request["lane"] != lane
            or request["release_manifest_sha256"] != release.manifest_sha256
            or request["lane_source_sha256"] != release.files[lane]
            or request["window_recipe"] != protocol["window_recipe"]):
        raise ValueError("Requested subset is outside the frozen corpus, split, and window contract")
    result = make_scoring_plan(records, tokenizer, request["documents"], request["window_recipe"],
                               vocabulary_size=size)
    if (len(result.owners) != request["expected_owned_targets"] or len(result.windows) != request["selected_windows"]
            or digest(result.owners) != request["exact_ordered_owner_sha256"]):
        raise ValueError("Reconstructed input selection differs in declared rows or owner identities")
    return result


def validate_release_adapters(args, protocol, tokenizer, size):
    recovered = {}
    for corpus, info in protocol["release_pins"].items():
        directory = args.project_root / info["canonical_directory"]
        release = load_release(directory, corpus, info["sha256"])
        dev = load_sources(release, directory, "dev")
        groups = groups_for(dev)
        group, ids = next(iter(groups.items()))
        first = [{"source_group": group,
                  "documents": [{"document_id": doc, "windows": "all"} for doc in ids]}]
        plan = make_scoring_plan(dev, tokenizer, first, protocol["window_recipe"], vocabulary_size=size)
        recovered[corpus] = {"release_generation": release.generation, "manifest_sha256": release.manifest_sha256, "source_sha256": release.files,
                             "split_counts": release.counts, "example_owner_sha256": digest(plan.owners),
                             "example_owned_targets": len(plan.owners), "example_document_ids": ids,
                             "official_scores": 0}
    return recovered


def execute(model, plan, protocol):
    checks = protocol["thresholds"]
    spec = protocol["scoring"]
    first, cpu = time.perf_counter(), time.process_time()
    actual = score_batched(model, plan, pad=model.config.eos_token_id,
                           head_tile=spec["head_tile_owned_tokens"], batch_rows=spec["batched_rows"])
    timing = {"batched_cpu_wall_s": time.perf_counter() - first, "batched_cpu_process_s": time.process_time() - cpu}
    first, cpu = time.perf_counter(), time.process_time()
    independent = score_oracle(model, plan, protocol["window_recipe"])
    timing.update({"isolated_oracle_wall_s": time.perf_counter() - first,
                   "isolated_oracle_process_s": time.process_time() - cpu})
    comparison = compare_oracle(actual, independent, checks)
    return {"batched": actual[0], "isolated_oracle": independent[0],
            "cpu_oracle_parity": comparison, "elapsed": timing}


def check_gpu_development(cpu, original, plan, thresholds):
    reference = {row["id"]: row for row in original["development"]["documents"]}
    new = {row["document_id"]: row for row in cpu["documents"]}
    rows = []
    for doc in plan.complete_documents:
        n = len(plan.tokens[doc]) - 1
        if n != new[doc]["owned_tokens"] or n != reference[doc]["owned_targets"]:
            raise ValueError("GPU and CPU document denominators differ")
        gpu_total, cpu_total = reference[doc]["nll_sum"], new[doc]["nll_sum"]
        rows.append({"document_id": doc, "owned_targets": n, "cpu_nll_sum": cpu_total, "gpu_nll_sum": gpu_total,
                     "cpu_minus_gpu_mean_nll": (cpu_total-gpu_total) / n})
    count = sum(row["owned_targets"] for row in rows)
    cpu_total, gpu_total = (math.fsum(row[f"{kind}_nll_sum"] for row in rows) for kind in ("cpu", "gpu"))
    cpu_mean, gpu_mean = cpu_total / count, gpu_total / count
    return {"same_owner_subset": True, "owned_tokens": count, "documents": rows,
            "cpu_total_nll": cpu_total, "gpu_total_nll": gpu_total,
            "cpu_mean_nll": cpu_mean, "gpu_mean_nll": gpu_mean, "cpu_minus_gpu_mean_nll": cpu_mean-gpu_mean,
            "cpu_ppl": math.exp(cpu_mean), "gpu_ppl": math.exp(gpu_mean),
            "passes": (abs(cpu_mean-gpu_mean) <= thresholds["cpu_vs_cuda_max_abs_subset_mean_nll"] and
                       max(abs(row["cpu_minus_gpu_mean_nll"]) for row in rows)
                       <= thresholds["cpu_vs_cuda_max_abs_per_document_mean_nll"])}


def paired_audit(args, protocol, release, plan, size):
    if args.experiments_root is None:
        raise ValueError("Paired audit requires the named experiments worktree")
    spec = protocol["first_pair"]
    results = []
    for job in spec["jobs"]:
        parent = args.experiments_root / spec["experiment_artifact"] / "trial" / job["id"]
        terminal = read_json(parent / "receipt.json")
        if terminal["status"] != "complete" or terminal["checkpoint_sha256"] != job["archive_sha256"]:
            raise ValueError("GPU result is outside the pinned completed first pair")
        start, cpu = time.perf_counter(), time.process_time()
        model, checkpoint = load_student(parent / "student.latest.pt", job["archive_sha256"],
                                         vocabulary_size=size, tensor_sha256=terminal["final_model_tensor_sha256"])
        if (checkpoint["identity"]["development_payload_sha256"] != release.files["dev"]
                or checkpoint["checkpoint_step"] != terminal["steps"]):
            raise ValueError("GPU development source or archived checkpoint step differs")
        loaded = {"checkpoint_verify_load_wall_s": time.perf_counter() - start,
                  "checkpoint_verify_load_process_s": time.process_time() - cpu}
        measured = execute(model, plan, protocol)
        row = {"job_id": job["id"], "gpu_receipt_sha256": sha256(parent / "receipt.json"),
               "checkpoint": checkpoint, "load_timing": loaded, **measured}
        row["gpu_subset"] = check_gpu_development(measured["batched"], terminal, plan, protocol["thresholds"])
        results.append(row)
        del model
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("select", "verify-releases", "score", "paired-audit"), required=True)
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, default=HERE / "protocol_g2.json")
    ap.add_argument("--corpus", choices=CORPORA, default="wikitext2")
    ap.add_argument("--lane", choices=("train", "dev"), default="dev")
    ap.add_argument("--release-dir", type=Path)
    ap.add_argument("--release-sha256")
    ap.add_argument("--source-dir", type=Path)
    ap.add_argument("--groups-json", type=Path, help="Explicit ordered source-group/window subset for select mode")
    ap.add_argument("--selection", type=Path)
    ap.add_argument("--selection-sha256")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--checkpoint-sha256")
    ap.add_argument("--tensor-sha256")
    ap.add_argument("--experiments-root", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output path for each run")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start, timing_start, cpu_start = clock(), time.perf_counter(), time.process_time()
    protocol = read_json(args.protocol)
    runtime = software(bind_cpu(protocol["device"]["os_logical_cpu"]))
    tokenizer, size = load_tokenizer(args.project_root, protocol)
    if args.mode == "verify-releases":
        body = {"adapters": validate_release_adapters(args, protocol, tokenizer, size), "passes": True}
    else:
        entry = protocol["release_pins"][args.corpus]
        directory = args.release_dir or (args.project_root / entry["canonical_directory"])
        release = load_release(directory, args.corpus, args.release_sha256 or entry["sha256"])
        docs = load_sources(release, args.source_dir or directory, args.lane)
        if args.mode == "select":
            custom = read_json(args.groups_json) if args.groups_json else None
            request = make_request(release, docs, tokenizer, size, protocol, args.lane, custom)
            args.output.write_bytes((json.dumps(request, indent=2, allow_nan=False) + "\n").encode("utf-8"))
            print(json.dumps({"request_sha256": sha256(args.output), "owned_targets": request["expected_owned_targets"],
                              "selected_windows": request["selected_windows"]}), flush=True)
            return
        if not args.selection or not args.selection_sha256 or sha256(args.selection) != args.selection_sha256:
            raise ValueError("Scoring requires the exact frozen subset request SHA-256")
        request = read_json(args.selection)
        plan = verify_request(release, docs, tokenizer, size, request, protocol, args.lane)
        if args.mode == "paired-audit":
            if (release.corpus != "wikitext2" or args.lane != "dev"
                    or release.manifest_sha256 != protocol["release_pins"]["wikitext2"]["sha256"]
                    or request != make_request(release, docs, tokenizer, size, protocol, args.lane)):
                raise ValueError("Paired experiment uses the preregistered generated WikiText-2 subset")
            comparison = paired_audit(args, protocol, release, plan, size)
            body = {"paired": comparison, "passes": all(row["cpu_oracle_parity"]["passes"]
                    and row["gpu_subset"]["passes"] for row in comparison)}
        else:
            if not args.checkpoint or not args.checkpoint_sha256:
                raise ValueError("Generic scoring requires a native archived checkpoint and its exact SHA-256")
            model, checkpoint = load_student(args.checkpoint, args.checkpoint_sha256, vocabulary_size=size,
                                             tensor_sha256=args.tensor_sha256)
            measurement = execute(model, plan, protocol)
            body = {"checkpoint": checkpoint, **measurement, "passes": measurement["cpu_oracle_parity"]["passes"]}
        body.update({"selection": request, "selection_sha256": args.selection_sha256})
    result = {"protocol_id": protocol["id"], "protocol_sha256": sha256(args.protocol), "argv": sys.argv,
              "runtime": runtime, "tokenizer": protocol["tokenizer"],
              "started_utc": start, "ended_utc": clock(), "active_wall_s": time.perf_counter()-timing_start,
              "active_cpu_s": time.process_time()-cpu_start, "confirmation_access": False, **body}
    write_json(args.output, result)
    print(json.dumps({"passes": result["passes"], "output": str(args.output), "sha256": sha256(args.output)},
                     sort_keys=True), flush=True)
    if not result["passes"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
