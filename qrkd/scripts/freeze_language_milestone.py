"""Freeze the verified four-fit language baseline and its parent identifiers."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NATIVE_RUNNER = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT_COMMIT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
EXTERNAL_PARTIAL = "649ffa7bbcd17a4c73b4b39adb714b9ae8122650"
REPRESENTATION = "499ef38726e1a5dcdc48ec95dc27eda24e99893b"
REPRESENTATION_REVIEW = "71d2d27000b96d6772b4dc2a6e377153d647302c"


def git_file(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def continuation_options(jobs: list[dict]) -> dict:
    fit_seconds = sum(job["metrics"]["active_wall_s"] for job in jobs)
    train_seconds = sum(job["wall_s_through_last_training_update"] for job in jobs)
    bench = json.loads((ROOT / "workstreams/tensor_networks/tn004/summary.json").read_bytes())
    timing = {
        row["method"]: row["warm"]["combined_s"]["median"]
        for row in bench["rows"] if row["n"] == 6 and row["mode"] == "f2"
    }
    return {
        "parent_baseline_id": "wikitext2-4080-four-v1/baseline-v1",
        "launch_requires_user_choice": True,
        "timing_units": "wall seconds, conditional on measured throughput",
        "A": {
            "question": "Does the one-block loss difference repeat across fresh paired seeds?",
            "design": "Two additional prespecified seeds, the same two arms and the same short dose. Compare all four seed-level effects and their variability.",
            "planned_additional_fits": 4, "estimated_fit_wall_s": fit_seconds,
            "basis": "Repeat the measured four-fit GPU workload, plus a single shared setup.",
        },
        "B": {
            "question": "Does the difference persist at twice the update dose?",
            "design": "Fork all four saved student, Adam and AMP states. Freeze the matched extension tape, verify its original 127-update prefix, then add 127 updates per fit and evaluate the same target owners.",
            "planned_continuations": 4, "extra_updates_per_fit": 127,
            "estimated_incremental_wall_s": fit_seconds,
            "alternative_from_initialization_wall_s": train_seconds + fit_seconds,
            "basis": "One additional training tranche and one evaluation at similar throughput. Fresh reload or registration overhead is extra.",
        },
        "C": {
            "question": "Does a two-block relation change quality or computational cost?",
            "design": "Keep the two original seeds, optimizer, dose and coefficient. Compare dense two-block fidelity with its exact classical tensor contraction on identical real pairs, then compare both student endpoints with the frozen one-block baseline.",
            "evidence_required": "Two-block value and student-gradient parity on real taps; four independent short fit receipts, paired development NLL and separately measured backend and whole-fit timing.",
            "planned_additional_fits": 4,
            "equal_throughput_reference_wall_s": fit_seconds,
            "cpu_two_block_benchmark_s": timing,
            "basis": "A four-fit GTX planning scenario at the baseline throughput. The two-block GPU increment requires calibration. Prior six-wire, twelve-pair, CPU fp64 forward and VJP medians provide separate backend references.",
            "benchmark_source": "workstreams/tensor_networks/tn004/summary.json",
        },
    }


def build_snapshot(run: Path, review_commit: str, review_path: str) -> dict:
    signed = git_file(review_commit, review_path)
    published_review = json.loads(signed)
    inspector = ROOT / "workstreams/reviewer/milestone1/inspect_fallback.py"
    result = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-X", "utf8", str(inspector), str(run), "--source", NATIVE_RUNNER],
        cwd=ROOT,
    ))
    if result["status"] != "verified_same_device_four_cell":
        raise ValueError("The independent inspector has not verified four cells")
    for field in ("cells", "paired", "time"):
        if result[field] != published_review[field]:
            raise ValueError(f"Signed numerical review differs from fresh execution for {field}")
    launch = json_lines(run / "launches.jsonl")
    log_lines = (run / "runner.stdout.log").read_text(encoding="utf-8-sig").splitlines()
    events = [json.loads(line) for line in log_lines if line.startswith("{")]
    endpoint_times = {item["job_id"]: item for item in events if item.get("event") == "fit_stop" and item["status"] == "complete"}
    starts = {item["job_id"]: item["at"] for item in events if item.get("event") == "fit_start"}
    jobs = []
    for cell in result["cells"]:
        family, seed = cell["native_family"], cell["seed"]
        slot = {"ordinary_kd": 3, "trig_r1": 0}[family]
        job = f"trial__development__{family}__s{slot}__{seed}"
        directory = run / "trial" / job
        receipt = json.loads((directory / "receipt.json").read_bytes())
        setup = json.loads((directory / "setup.json").read_bytes())["identity"]
        seal = json.loads((directory / "endpoint-seal.json").read_bytes())
        if seal["job_id"] != job or seal["initialization_sha256"] != cell["init"]:
            raise ValueError(f"Endpoint identity differs for {job}")
        terminated = endpoint_times[job]["at"]
        elapsed = (datetime.fromisoformat(terminated) - datetime.fromisoformat(starts[job])).total_seconds()
        progress = json_lines(directory / "progress.jsonl")
        jobs.append({
            "job_id": job, "recipe": receipt["trial"], "metrics": cell,
            "total_development_nll": receipt["development"]["total_nll"],
            "start_utc": starts[job], "end_utc": terminated, "fit_including_seal_wall_s": elapsed,
            "wall_s_through_last_training_update": progress[-1]["active_wall_s"],
            "student_architecture": setup["architecture"], "optimizer": setup["optimizer"],
            "source_files": seal["files"],
        })
    handoff = json.loads(git_file(INPUT_COMMIT, "handoff/wiki4080/INPUTS-READY.json"))
    return {
        "schema_version": 1, "baseline_id": "wikitext2-4080-four-v1/baseline-v1",
        "experiment": result["experiment"], "execution": result["execution"],
        "device": launch[0]["device"], "protocol": "WikiText-2 short-dose paired development study",
        "runner_commit": NATIVE_RUNNER, "launcher_commit": launch[0]["launcher_commit"],
        "launcher_sha256": launch[0]["launcher_sha256"], "queue_sha256": launch[0]["queue_sha256"],
        "external_partial": {"commit": EXTERNAL_PARTIAL, "fits": 0, "paired_effects": [None, None]},
        "input_commit": INPUT_COMMIT, "zip_sha256": handoff["zip_sha256"],
        "input_members": handoff["members"], "teacher_source": handoff["teacher"],
        "owner_commit": result["owner_ref"], "representation_commit": REPRESENTATION,
        "representation_review_commit": REPRESENTATION_REVIEW, "independent_review_commit": review_commit,
        "independent_review_path": review_path, "independent_review_sha256": sha256(signed),
        "fits": jobs, "paired_loss_effects": result["paired"], "wall": result["time"],
        "continuation_options": continuation_options(jobs),
        "launches": launch, "scope": result["scope"], "output_directory_at_measurement": str(run),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--review-commit", required=True)
    parser.add_argument("--review-path", required=True, help="Tracked JSON numerical assessment at the signed review commit")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    snapshot = build_snapshot(args.run.resolve(), args.review_commit, args.review_path)
    content = (json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        try:
            os.link(temporary, args.output)
        except FileExistsError:
            if args.output.read_bytes() != content:
                raise ValueError("Different snapshot already exists at the requested path")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{sha256(content)}  {args.output}")


if __name__ == "__main__":
    main()
