"""Run the bounded, exclusive REP-to-BASE GPU interleave after a verified pause."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from first_block import QUEUE_PIN, digest, read


ROOT = Path(__file__).resolve().parents[3]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=30).decode("utf-8").strip()


def running(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = wintypes.DWORD, wintypes.BOOL, wintypes.DWORD
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = wintypes.HANDLE, wintypes.DWORD
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    synchronize = 0x00100000
    handle = kernel.OpenProcess(synchronize, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER for a nonexistent positive PID.
            return False
        raise ctypes.WinError(error)
    try:
        status = kernel.WaitForSingleObject(handle, 0)
        if status not in (0, 258):  # WAIT_OBJECT_0, WAIT_TIMEOUT.
            raise ctypes.WinError(ctypes.get_last_error())
        return status == 258
    finally:
        kernel.CloseHandle(handle)


def store(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def freeze_pause(queue, out, pid):
    previous = read(queue / "queue_status.json")
    marker = read(queue / "pause.request")
    if (previous["status"] != "checkpointed" or previous["exit_code"] != 0 or previous["pid"] != pid or
            marker["supervisor_pid"] != pid or previous["frozen_queue"]["commit"] != QUEUE_PIN or running(pid)):
        raise ValueError("REP handoff requires the named supervisor's confirmed checkpointed exit.")
    for name in ("queue_status.json", "queue_events.jsonl", "pause.request"):
        shutil.copyfile(queue / name, out / name)
    for visit in previous["visited"]:
        if visit["status"] != "checkpointed":
            continue
        trial = queue / visit["trial_id"]
        snapshot = out / trial.name
        snapshot.mkdir()
        for basename in ("checkpoint_latest.pt", "status.json", "segments.jsonl", "manifest.json", "resolved_config.json", "epochs.json"):
            path = trial / basename
            if path.is_file():
                shutil.copyfile(path, snapshot / basename)
        manifest = read(snapshot / "manifest.json")
        if digest(snapshot / "checkpoint_latest.pt") != manifest["artifacts_sha256"]["checkpoint_latest.pt"]:
            raise ValueError("The paused REP checkpoint has a different recorded digest.")
    return previous


def files(root):
    listed = git(root, "ls-files", "src/qrkd", "scripts", "configs", "research/protocols")
    return {name:digest(root / name) for name in listed.splitlines()}


def launch(name, argv, cwd, out, journal, timeout=None):
    start = time.monotonic()
    row = {"stage": name, "cwd": str(cwd), "argv": argv, "started_at":utc(), "stdout_stderr":str(out / f"{name}.log")}
    journal["stages"].append(row)
    with Path(row["stdout_stderr"]).open("x", encoding="utf-8") as logs:
        with subprocess.Popen(argv, cwd=cwd, stdout=logs, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            row["pid"] = child.pid
            store(out / "interleave.json", journal)
            print(f"stage={name} pid={child.pid} log={row['stdout_stderr']}", flush=True)
            try:
                row["exit_code"] = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # A bounded calibration trains disposable weights. Trial jobs exit cooperatively.
                row["timed_out"] = True
                child.terminate()
                row["exit_code"] = child.wait()
    row.update(finished_at=utc(), wall_seconds=time.monotonic() - start)
    store(out / "interleave.json", journal)
    print(f"stage={name} exit={row['exit_code']} wall_seconds={row['wall_seconds']:.3f}", flush=True)
    return row["exit_code"]


def run(args):
    queue, out = args.rep_queue.resolve(), args.output.resolve()
    source = args.source_root.resolve()
    if not all(path.is_relative_to(ROOT / "artifacts") for path in (source, out, queue)):
        raise ValueError("Use isolated source, queue and output under the experiments artifacts directory.")
    if git(source, "rev-parse", "HEAD") != args.source_commit or git(source, "status", "--porcelain"):
        raise ValueError("The exact clean BASE source is required.")
    ledger_path = args.ledger_dir.resolve() / "language-manifest.json"
    if digest(ledger_path) != args.ledger_manifest_sha256:
        raise ValueError("The v2 ledger must match the provided coordinator digest.")
    out.mkdir(parents=True, exist_ok=False)
    before = freeze_pause(queue, out, args.rep_pid)
    for name, expected in before["sources"].items():
        normalized = hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if normalized != expected:
            raise ValueError(f"The REP resume sources changed: {name}.")
    journal = {"schema_version":1, "started_at":utc(), "rep_original_pid":args.rep_pid,
               "rep_queue_commit":QUEUE_PIN, "rep_prior_wall_seconds":before["wall_seconds"],
               "rep_before_files_sha256":{p.relative_to(out).as_posix():digest(p) for p in out.rglob("*") if p.is_file()},
               "base_source":str(source), "base_git_commit":args.source_commit, "base_git_dirty":False,
               "base_file_sha256":files(source), "ledger":str(ledger_path), "ledger_sha256":args.ledger_manifest_sha256,
               "language_administrative_minutes":args.language_minutes,
               "transition_policy":"four completed first-seed vision fidelity endpoints; fixed language C01 order; unchanged REP continuation",
               "stages":[]}
    store(out / "interleave.json", journal)
    prefix = [sys.executable, "-s", "-B", "-X", "utf8"]
    base = prefix + ["scripts/run_comparative_language.py", "--device", "cuda", "--model", str(args.model.resolve()),
                     "--language", str(args.language.resolve()), "--ledger-dir", str(ledger_path.parent),
                     "--ledger-manifest-sha256", args.ledger_manifest_sha256]
    cal, study = out / "language-calibration", out / "language-c01"
    budget = args.language_minutes * 60
    deadline = time.monotonic() + budget
    calibration_rc = launch("language-calibrate", base + ["--mode", "calibrate", "--output", str(cal)],
                            source, out, journal, timeout=budget)
    remaining = (deadline - time.monotonic()) / 60
    trial_rc = None
    if calibration_rc == 0 and remaining > 0:
        argv = base + ["--mode", "trial", "--calibration-dir", str(cal), "--output", str(study),
                       "--max-new-jobs", "24", "--wall-minutes", str(remaining),
                       "--stop-file", str(out / "pause-language.request")]
        trial_rc = launch("language-c01", argv, source, out, journal)
    journal["language_finished_at"] = utc()
    journal["language_exit_codes"] = {"calibration": calibration_rc, "c01": trial_rc}
    journal["language_segment_wall_seconds"] = time.monotonic() - (deadline - budget)
    journal["language_receipts_sha256"] = {p.relative_to(out).as_posix():digest(p) for p in (
        cal / "training-only-calibration.json", cal / "frozen-inputs.json",
        study / "study-identity.json", study / "administrative-pauses.jsonl",
        study / "trial-phase-summary.json",
    ) if p.is_file()}
    store(out / "interleave.json", journal)
    continuation = 480 - before["wall_seconds"] / 60
    if continuation <= 0:
        return calibration_rc or trial_rc or 0
    pause = queue / "pause.request"
    if digest(pause) != digest(out / "pause.request"):
        raise ValueError("The vision stop marker changed during interleave.")
    pause.unlink()
    argv = prefix + ["scripts/run_vision_trial.py", "--vision-root", str(args.vision_root.resolve()),
                     "--output", str(queue), "--mode", "all", "--wall-minutes", str(continuation),
                     "--stop-file", str(pause)]
    vision_rc = launch("vision-resume", argv, ROOT, out, journal)
    return vision_rc or calibration_rc or trial_rc or 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rep-queue", "output", "source-root", "ledger-dir", "model", "language", "vision-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--ledger-manifest-sha256", required=True)
    parser.add_argument("--rep-pid", type=int, required=True)
    parser.add_argument("--language-minutes", type=float, default=90.0)
    args = parser.parse_args()
    if not 0 < args.language_minutes <= 90:
        parser.error("Interleave allocation must be in (0, 90] minutes.")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
