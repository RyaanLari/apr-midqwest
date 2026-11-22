"""Prepare and execute the registered BASE-002 comparative MNIST development jobs."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import sha256
from qrkd.comparative_design import digest, queue_record, registered_queue
from qrkd.comparative_vision import (append_json, bind_cpu, load_prepared_teacher, official_train_inputs,
                                     prepare_teacher, read_json, write_json)
from qrkd.comparative_vision_train import run_student, training_only_calibration
from qrkd.language_training import _run_lock


def run_queue(phase, inputs, teacher, receipt, registration, design, out, runtime, load_cost, maximum):
    calibration = read_json(out / "training-only-calibration.json")
    calibration_load = read_json(out / "calibration-device.json")["load_cost"]
    allowance = registration["resources"]["vision_equal_compute_group_seconds"]
    run_path = out / phase
    run_path.mkdir(exist_ok=True)
    queue = registered_queue(design, phase)
    groups = sorted({item.group for item in queue})
    prep = read_json(out / "prepared-inputs.json")
    run_load = out / f"{phase}-process-cost.jsonl"
    append_json(run_load, {**load_cost, "runtime": runtime})
    process_costs = [json.loads(line) for line in run_load.read_text(encoding="utf-8").splitlines()]
    common_wall = (prep["loading_wall_s"] + receipt["active_wall_s"] + calibration["active_wall_s"]
                   + calibration_load["wall_s"] + sum(item["wall_s"] for item in process_costs))
    common_cpu = (prep["loading_cpu_s"] + receipt["active_cpu_s"] + calibration["active_cpu_s"]
                  + calibration_load["cpu_s"] + sum(item["cpu_s"] for item in process_costs))
    spent = {group: common_wall for group in groups}
    results = {}
    for item in queue:
        path = run_path / item.id / "receipt.json"
        if path.exists():
            result = read_json(path)
            spent[item.group] += result["active_wall_s"]
            results[item.id] = result
    new = 0

    def snapshot():
        eligible = {group: sum(row["status"] == "complete" for row in results.values()
                               if row["trial"]["group"] == group) for group in groups}
        write_json(run_path / "summary.json", {
            "phase": phase, "scheduled": len(queue), "finished": len(results), "complete_per_group": eligible,
            "common_preparation": {"measured_shared_wall_s": common_wall, "measured_shared_cpu_s": common_cpu,
                                   "cold_wall_s_each_group": common_wall, "shared_charge_count": 1},
            "total_measured_worker_wall_s": common_wall + sum(row["active_wall_s"] for row in results.values()),
            "group_cold_wall_s": spent, "limit_wall_s": allowance if phase == "compute" else None,
            "unused_group_s": {k: max(0, allowance-v) for k, v in spent.items()} if phase == "compute" else {},
            "jobs": [{key: row[key] for key in
                      ("job_id", "status", "steps", "active_wall_s", "active_cpu_s", "development", "error")}
                     for row in results.values()]})
    snapshot()
    for item in queue:
        if item.id in results:
            continue
        remaining = allowance - spent[item.group] if phase == "compute" else math.inf
        if remaining <= 0:
            continue
        if maximum is not None and new >= maximum:
            break
        result = run_student(inputs, teacher, receipt["model_sha256"], item, registration,
                             run_path / item.id, remaining, runtime)
        new += 1
        results[item.id] = result
        spent[item.group] += result["active_wall_s"]
        snapshot()
        print(json.dumps(snapshot_result(result), sort_keys=True), flush=True)
    return len(results)


def retry_feature_match(inputs, teacher, receipt, registration, design, out, runtime, load_cost):
    """Recover the unchanged registered slots after their pre-update nested-key failure."""
    append_json(out / "feature-match-retry-process-cost.jsonl", {**load_cost, "runtime": runtime})
    trials = [item for item in registered_queue(design, "trial") if item.family == "feature_match"]
    for item in trials:
        job = out / "trial" / item.id
        failed = read_json(job / "receipt.json")
        if (failed["status"] != "failed" or failed["steps"] != 0
                or "KeyError: 'calibration_ridge'" not in failed["error"]):
            raise ValueError(f"No prospectively unchanged technical retry for {item.id}")
        corrected = run_student(inputs, teacher, receipt["model_sha256"], item, registration,
                                job / "retry-ridge-keypath", math.inf, runtime)
        print(json.dumps(snapshot_result(corrected), sort_keys=True), flush=True)
    return len(trials)


def retry_compute_io(inputs, teacher, receipt, registration, design, out, runtime, load_cost):
    """Repeat only exact slots that hit a checkpoint-file sharing error before scoring."""
    path = out / "compute"
    earlier = read_json(path / "summary.json")
    limit = registration["resources"]["vision_equal_compute_group_seconds"]
    startup = out / "compute-retry-process-cost.jsonl"
    append_json(startup, {**load_cost, "runtime": runtime})
    repeated_setup = sum(json.loads(line)["wall_s"] for line in startup.read_text(encoding="utf-8").splitlines())
    spent = {group: seconds + repeated_setup for group, seconds in earlier["group_cold_wall_s"].items()}
    recorded = []
    for item in registered_queue(design, "compute"):
        job = path / item.id
        if not (job / "receipt.json").exists():
            continue
        original = read_json(job / "receipt.json")
        error = original["error"] or ""
        if original["status"] != "failed" or "WinError" not in error or "training_io.py" not in error:
            continue
        retry = job / "retry-checkpoint-sharing"
        if (retry / "receipt.json").exists():
            recovered = read_json(retry / "receipt.json")
        elif spent[item.group] < limit:
            recovered = run_student(inputs, teacher, receipt["model_sha256"], item, registration,
                                    retry, limit-spent[item.group], runtime)
        else:
            continue
        spent[item.group] += recovered["active_wall_s"]
        recorded.append(recovered)
        print(json.dumps(snapshot_result(recovered), sort_keys=True), flush=True)
    write_json(out / "compute-retry-summary.json", {"final_cold_group_wall_s": spent,
                                                    "retry_results": [snapshot_result(row) for row in recorded]})
    return len(recorded)


def snapshot_result(result):
    return {key: result[key] for key in ("job_id", "status", "steps", "development",
                                         "active_wall_s", "active_cpu_s", "error")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "calibrate", "trial", "compute", "retry-feature-match", "retry-compute-io"), required=True)
    parser.add_argument("--max-new-jobs", type=int)
    options = parser.parse_args()
    if options.max_new_jobs is not None and options.max_new_jobs < 1:
        parser.error("--max-new-jobs must be positive")
    options.output.mkdir(parents=True, exist_ok=True)
    with _run_lock(options.output):
        execute(options)


def execute(options):
    registration = read_json(ROOT / "configs/experiments/base002_registration.json")
    design = read_json(ROOT / registration["design_path"])
    runtime = bind_cpu(registration["resources"]["vision_cpu_logical_affinity"])
    runtime.update({"python": sys.executable, "python_version": list(sys.version_info[:3]),
                    "argv": sys.argv, "source_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})

    marker = options.output / "prepared-inputs.json"
    start, cpu_start = time.perf_counter(), time.process_time()
    inputs = official_train_inputs(options.data_root, options.ledger_dir)
    queue = queue_record(design)
    identity = {"registration_sha256": digest(registration), "inputs": inputs.provenance,
                "queue_sha256": queue["queues_sha256"]}
    prep = {**identity, "runtime": runtime,
            "loading_wall_s": time.perf_counter() - start, "loading_cpu_s": time.process_time() - cpu_start}
    if marker.exists():
        previous = read_json(marker)
        if any(previous[key] != value for key, value in identity.items()):
            raise ValueError("Output directory already binds a different study")
        if read_json(options.output / "registered-queues.json") != queue:
            raise ValueError("Retained queue manifest differs from design")
    elif options.mode == "prepare":
        write_json(marker, prep)
        write_json(options.output / "registered-queues.json", queue)
    else:
        raise ValueError("Run fit-only prepare before calibration or student training")
    if options.mode == "prepare":
        final = prepare_teacher(inputs, registration, options.output)
        print(f"Frozen comparative teacher tensor SHA256 {final['model_sha256']}", flush=True)
        return
    frozen = options.output / "teacher.pt"
    teacher, receipt = load_prepared_teacher(frozen, inputs, registration)
    file_hash = sha256(frozen)
    if read_json(options.output / "teacher-receipt.json")["checkpoint_sha256"] != file_hash:
        raise ValueError("Retained teacher archive bytes differ from teacher receipt")
    load_cost = {"wall_s": time.perf_counter() - start, "cpu_s": time.process_time() - cpu_start}
    if options.mode == "calibrate":
        result = training_only_calibration(inputs, teacher, registration, design, options.output)
        write_json(options.output / "calibration-device.json", {"runtime": runtime, "load_cost": load_cost})
        print(result, flush=True)
    elif options.mode == "retry-compute-io":
        done = retry_compute_io(inputs, teacher, receipt, registration, design, options.output, runtime, load_cost)
        print(f"Recorded {done} exact-slot checkpoint-sharing retries", flush=True)
    elif options.mode == "retry-feature-match":
        done = retry_feature_match(inputs, teacher, receipt, registration, design, options.output, runtime, load_cost)
        print(f"Recorded {done} exact-slot feature-match retries", flush=True)
    else:
        done = run_queue(options.mode, inputs, teacher, receipt, registration, design,
                         options.output, runtime, load_cost, options.max_new_jobs)
        print(f"Recorded {done} jobs in phase {options.mode}", flush=True)


if __name__ == "__main__":
    main()
