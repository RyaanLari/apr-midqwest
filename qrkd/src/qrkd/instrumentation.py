"""Run and replay the starter numerical oracle in an isolated CPU process."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import uuid

from .cli import git_info, read_json, sha256, write_json
from .instrumentation_resources import environment, peak_process_memory


TASK_ID = "EXP-001"
PROTOCOL = "research/protocols/EXP-001-v1.json"
SPEC_ID = "diagnostic-starter-numerical-smoke-v1"
CONFIG = "configs/experiments/smoke.json"
SCRIPT = "scripts/run_instrument.py"
RESULT = "smoke_results.json"
SOURCES = (
    SCRIPT, "src/qrkd/__init__.py", "src/qrkd/cli.py",
    "src/qrkd/instrumentation.py", "src/qrkd/instrumentation_resources.py", "src/qrkd/windows_job.py",
    "src/qrkd/smoke.py", "src/qrkd/numerics.py",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _text_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _code_record(root: Path) -> dict:
    record = git_info(root)
    record["tracked_patch_sha256"] = None
    record["status_porcelain"] = None
    record["source_files_sha256"] = {path: _text_sha256(root / path) for path in SOURCES}
    if record["commit"] is not None:
        for field, args in (
            ("tracked_patch_sha256", ["diff", "--no-ext-diff", "--binary", "HEAD"]),
            ("status_porcelain", ["status", "--porcelain=v1", "--untracked-files=all"]),
        ):
            result = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=15)
            if result.returncode == 0:
                record[field] = (
                    hashlib.sha256(result.stdout).hexdigest()
                    if field == "tracked_patch_sha256"
                    else result.stdout.decode("utf-8", errors="replace").splitlines()
                )
    return record


def worker(directory: Path) -> int:
    """Child entry point. Persist resources even when the numerical workload fails."""
    cpu_start = time.process_time_ns()
    wall_start = time.perf_counter_ns()
    try:
        from .smoke import run_smoke

        result = run_smoke(directory, directory / "resolved_config.json")
        print(json.dumps(result["summary"], sort_keys=True), flush=True)
        return 0 if result["passed"] else 1
    finally:
        write_json(directory / "child_resources.json", {
            "workload_wall_seconds": (time.perf_counter_ns() - wall_start) / 1e9,
            "workload_cpu_seconds": (time.process_time_ns() - cpu_start) / 1e9,
            "wall_clock": "time.perf_counter_ns delta",
            "cpu_clock": "time.process_time_ns delta (child user plus system)",
            "peak_resident_memory": peak_process_memory(),
            "memory_scope": "Child process lifetime up to the sample after workload execution.",
        })


def run_child(command: list[str], root: Path, directory: Path, timeout: float) -> dict:
    """Supervise the diagnostic and release its logs before reporting a timeout."""
    exit_code = None
    pid = None
    error = None
    termination = None
    started = _utc_now()
    clock_start = time.perf_counter_ns()
    if os.name == "nt":
        from .windows_job import WindowsJobProcess as launch
    else:
        launch = subprocess.Popen
    with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
        try:
            child = launch(command, cwd=root, stdout=stdout, stderr=stderr)
        except OSError as exc:
            status, error = "launch_failed", str(exc)
        else:
            with child:
                pid = child.pid
                try:
                    exit_code = child.wait(timeout=timeout)
                    status = "succeeded" if exit_code == 0 else "failed"
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    if os.name == "nt":
                        termination = child.stop_tree()
                    else:
                        child.kill()
                        termination = {"method": "direct_child_kill"}
                    exit_code = child.wait()
                    status = "timed_out" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
    return {
        "started_at": started, "finished_at": _utc_now(), "pid": pid,
        "status": status, "child_exit_code": exit_code, "launch_error": error,
        "termination": termination,
        "child_elapsed_wall_seconds": (time.perf_counter_ns() - clock_start) / 1e9,
        "wall_clock": "Parent time.perf_counter_ns delta around child spawn through reap, including log file open/close.",
        "timeout_seconds": timeout,
    }


def verify(directory: Path) -> dict:
    record = read_json(directory / "manifest.json")
    if record["execution"]["status"] == "running":
        raise ValueError("Run still has a running manifest.")
    hashes = record["artifact_sha256"]
    if not {"environment.json", "resolved_config.json", "stdout.log", "stderr.log"} <= hashes.keys():
        raise ValueError("Manifest is missing required artifact hashes.")
    if record["execution"]["status"] == "succeeded" and not {RESULT, "child_resources.json"} <= hashes.keys():
        raise ValueError("Successful run is missing result or resource hashes.")
    if hashes["resolved_config.json"] != record["input_config"]["sha256"]:
        raise ValueError("Inconsistent config hashes in manifest.")
    for name, expected in hashes.items():
        if Path(name).name != name or name in ("manifest.json", ".", ".."):
            raise ValueError(f"Invalid artifact name: {name}")
        if sha256(directory / name) != expected:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
    return record


def run(
    root: Path, config: Path, directory: Path | None, timeout: float,
    replay_from: Path | None = None,
) -> tuple[Path, dict]:
    code = _code_record(root)
    original = None
    if replay_from is not None:
        original = verify(replay_from)
        if original["execution"]["status"] != "succeeded" or original["protocol"]["path"] != PROTOCOL:
            raise ValueError("Replay requires a successful run of this protocol.")
        if code["source_files_sha256"] != original["code"]["source_files_sha256"]:
            raise ValueError("Replay code differs from the original source files.")
        if _text_sha256(root / PROTOCOL) != original["protocol"]["sha256"]:
            raise ValueError("Replay protocol differs from the original protocol.")
        config = replay_from / "resolved_config.json"
        timeout = original["execution"]["timeout_seconds"]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = directory or root / "artifacts" / f"exp-001-{stamp}-{uuid.uuid4().hex[:8]}"
    directory = directory.resolve()
    # Read before reserving the output directory so a missing input cannot leave an empty run.
    config_bytes = config.read_bytes()
    from .smoke import DEFAULT_CONFIG

    config_data = json.loads(config_bytes)
    if not isinstance(config_data, dict) or config_data.keys() != DEFAULT_CONFIG.keys():
        raise ValueError("Provide all starter smoke configuration fields explicitly.")
    directory.mkdir(parents=True, exist_ok=False)
    copied_config = directory / "resolved_config.json"
    copied_config.write_bytes(config_bytes)
    command = [sys.executable, "-X", "utf8", str(root / SCRIPT), "_worker", str(directory)]
    write_json(directory / "environment.json", environment())

    config_arg = str(config.relative_to(root) if config.is_relative_to(root) else config)
    record: dict[str, Any] = {
        "schema_version": "1.0", "run_id": directory.name, "task_id": TASK_ID,
        "question_ids": ["F01", "A04"], "phase": "diagnostic",
        "evidence_category": "numerical check", "specification_id": SPEC_ID,
        "protocol": {"path": PROTOCOL, "sha256": _text_sha256(root / PROTOCOL)},
        "source_and_protocol_hash_scope": "Content bytes with CRLF normalized to LF.",
        "code": code, "launcher_pid": os.getpid(),
        "input_config": {"path": config_arg, "copied_path": copied_config.name, "sha256": sha256(copied_config)},
        "seeds": {"python_random": config_data["seed"]},
        "precision": "Python float / complex with binary64 components",
        "dataset": None, "tokenizer": None, "teacher": None, "student": None,
        "scope": "Starter dense numerical identities, finite differences and process instrumentation.",
        "execution": {"status": "running", "command_argv": command, "working_directory": str(root)},
        "reproduction_command_argv": [
            sys.executable, "-X", "utf8", SCRIPT, "run", "--config", config_arg,
            "--timeout-seconds", str(timeout),
        ],
        "replay": None,
    }
    manifest = directory / "manifest.json"
    write_json(manifest, record)
    execution = run_child(command, root, directory, timeout)
    record["execution"].update(execution)
    result = read_json(directory / RESULT, default={})
    if execution["status"] == "succeeded" and (
        not result.get("passed") or not (directory / "child_resources.json").exists()
    ):
        record["execution"]["status"] = "incomplete_evidence"
    record["metrics_summary"] = result.get("summary")
    record["resolved_config_canonical_sha256"] = result.get("configuration_sha256")
    record["resources"] = read_json(directory / "child_resources.json", default={}) or None
    record["uncertainty"] = "One cold process per run. Replay verifies the numerical result digest; resource observations can vary."
    record["device_work"] = {"gpu_used": False, "qpu_shots": 0, "paid_compute_used": False}
    record["artifact_sha256"] = {
        path.name: sha256(path) for path in sorted(directory.iterdir()) if path.is_file() and path != manifest
    }
    if replay_from is not None and original is not None:
        matches = record["artifact_sha256"].get(RESULT) == original["artifact_sha256"][RESULT]
        record["replay"] = {
            "run_id": original["run_id"],
            "original_manifest_sha256": sha256(replay_from / "manifest.json"),
            "numerical_result_sha256_matches": matches,
        }
        if not matches and record["execution"]["status"] == "succeeded":
            record["execution"]["status"] = "replay_mismatch"
    write_json(manifest, record)
    return directory, record
