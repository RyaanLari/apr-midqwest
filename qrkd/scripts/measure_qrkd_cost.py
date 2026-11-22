#!/usr/bin/env python3
"""Run COST-001 classical measurements and conditional circuit accounting."""

import argparse
import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "workstreams/classical_baselines/cost001"))
PROTOCOL = ROOT / "research/protocols/COST-001-v1.md"
CONFIG = ROOT / "configs/experiments/cost_001_reference.json"


def pin_cpu(index):
    if index is None:
        return
    if index < 0:
        raise ValueError("CPU index must be nonnegative")
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.c_size_t(1 << index)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, {index})


def host_scenarios(profile, config):
    steps = profile["cpu_step_measurements"]
    cold = steps["dense_cold"]["wall_seconds_instrumented_step"]
    warm = statistics.median(item["wall_seconds_instrumented_step"] for item in steps["dense_warm"])
    setup = sum(item["wall_seconds"] for item in profile["setup_events"])
    student_init = statistics.median([
        next(e["wall_seconds"] for e in step["events"] if e["stage"] == "student_optimizer_initialization")
        for step in steps["dense_warm"]
    ])
    scenarios = {}
    for item in config["cost_scenarios"]:
        students, horizon, builds = item["students"], item["steps_each"], item["teacher_builds"]
        count = students * horizon
        modeled_step_wall = cold * builds + warm * (count - builds)
        scenarios[item["name"]] = {
            "student_steps": count, "teacher_model_forwards_and_target_builds": builds,
            "modeled_repeated_instrumented_step_seconds": modeled_step_wall,
            "modeled_repeated_step_seconds_per_optimizer_step": modeled_step_wall / count,
            "measured_one_time_host_data_teacher_setup_seconds": setup,
            "modeled_fresh_student_initialization_seconds": student_init * students,
            "modeled_total_including_these_startup_terms_seconds": modeled_step_wall + setup + student_init * students,
            "evaluation_checkpoint_queue_and_write_overheads": None,
        }
    return {"cold_observation_seconds": cold, "warm_median_seconds": warm,
            "scope": "same-byte/order batch repeated sensitivity based on this CPU trace; no live run timing extrapolation to new batches",
            "scenarios": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retained-artifacts", type=Path, required=True)
    parser.add_argument("--vision-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-index", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pin_cpu(args.cpu_index)

    import torch
    from qrkd.cli import write_json
    from qrkd.instrumentation_resources import peak_process_memory
    from reference import accepted_records, check_gradient, identity, read_json, schedule_examples
    from training_probe import profile_suite

    config = read_json(CONFIG)
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = datetime.now(timezone.utc).isoformat()
    wall, cpu = time.perf_counter(), time.process_time()
    record = {
        "task_id": config["task_id"], "attempt_id": config["attempt_id"], "questions": config["question_ids"],
        "run_id": args.output.name, "status": "failed", "protocol": identity(PROTOCOL), "config": identity(CONFIG),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_status": subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() or None,
        "interpreter": sys.executable, "original_argv": sys.orig_argv, "started_at": started, "pid": os.getpid(),
        "environment": {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
                        "device": "cpu", "threads": config["cpu_threads"], "logical_cpu": args.cpu_index},
        "actual_gpu_executions": 0, "actual_qpu_shots": 0, "holdout_accessed": False,
    }
    try:
        archived, selected = accepted_records(args.retained_artifacts.resolve(), config)
        record["archived_measured_resources"] = archived
        profile = profile_suite(selected, args.vision_root.resolve(), config)
        record["cpu_instrumented_profile"] = profile
        record["cpu_same_batch_amortization"] = host_scenarios(profile, config)
        metadata = selected["step"]["relation_metadata"]["student"]
        record["conditional_device_work"] = schedule_examples(
            config, selected["step"]["draw"]["quantum"], metadata["bank_rows"],
        )
        record["ideal_occurrence_gradient_check"] = check_gradient(config)
        record["calibration_mitigation_compile_queue_transfer_energy"] = None
        record["status"] = "passed"
    except Exception as error:
        record["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record.update(wall_seconds=time.perf_counter() - wall, process_cpu_seconds=time.process_time() - cpu,
                      peak_process_resident_memory=peak_process_memory(), finished_at=datetime.now(timezone.utc).isoformat())
        output = args.output / "ledger.json"
        write_json(output, record)
        write_json(args.output / "manifest.json", {
            "status": record["status"], "run_id": record["run_id"], "code_commit": record["code_commit"],
            "dirty_status": record["dirty_status"], "protocol": identity(PROTOCOL),
            "config": identity(CONFIG), "ledger.json": identity(output),
            "resources": record["peak_process_resident_memory"],
        })
    print("COST-001 classical and conditional ledgers verified", args.output, flush=True)


if __name__ == "__main__":
    main()
