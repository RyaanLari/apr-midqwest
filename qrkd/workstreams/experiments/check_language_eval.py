"""Replay the frozen SPEC-002 model-free known answers and retain raw evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import os
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from qrkd.cli import git_info, sha256, write_json
from qrkd.instrumentation_resources import peak_process_memory
from test_language_eval import LanguageEvaluationTests, TOY_VOCAB, diagnostic_results

PROTOCOL = "research/protocols/SPEC-002-v1.json"
FILES = (
    "src/qrkd/language_eval.py", "tests/test_language_eval.py",
    "workstreams/experiments/check_language_eval.py", PROTOCOL,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    code = git_info(ROOT)
    code["source_files_sha256"] = {name: sha256(ROOT / name) for name in FILES}
    output.mkdir(parents=True, exist_ok=False)
    start = utc_now()
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    with (output / "tests.log").open("w", encoding="utf-8", newline="\n") as log:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(LanguageEvaluationTests)
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    metrics_error = None
    if result.wasSuccessful():
        try:
            write_json(output / "metrics.json", diagnostic_results())
            (output / "toy_vocab.json").write_bytes(TOY_VOCAB)
        except (OSError, ValueError, TypeError, OverflowError) as error:
            metrics_error = str(error)
    ok = result.wasSuccessful() and metrics_error is None
    child_resources = {
        "workload_wall_seconds": (time.perf_counter_ns() - wall) / 1e9,
        "workload_process_cpu_seconds": (time.process_time_ns() - cpu) / 1e9,
        "peak_resident_memory": peak_process_memory(),
        "scope": "One model-free interpreter, time measured after runner imports; memory includes prior imports.",
    }
    manifest = {
        "schema_version": "1.0",
        "run_id": output.name, "task_id": "SPEC-002", "attempt_id": "L1", "question_ids": ["A04"],
        "evidence_category": "numerical check", "phase": "model-free diagnostic",
        "code": code, "protocol": {"path": PROTOCOL, "sha256": code["source_files_sha256"][PROTOCOL]},
        "specification_id": "SPEC-002-v1",
        "source_specification_ids": ["S01-arxiv2508.13054v1", "S02-index-bc5f6bd8"],
        "command_argv": [sys.executable, "-B", "-X", "utf8", *sys.argv],
        "started_at": start, "completed_at": utc_now(), "pid": os.getpid(),
        "status": "succeeded" if ok else "failed", "exit_code": 0 if ok else 1,
        "test_summary": {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors)},
        "metrics_error": metrics_error,
        "environment": {"python": sys.version, "python_executable": sys.executable, "os": platform.platform(),
                        "processor": platform.processor(), "numerical_precision": "binary64", "dependencies": "stdlib"},
        "resources": child_resources,
        "artifact_sha256": {path.name: sha256(path) for path in sorted(output.iterdir())},
        "scope": "Synthetic logits and split, tokenizer and window fixtures. No model weights, seeds or real dataset.",
    }
    write_json(output / "manifest.json", manifest)
    print("PASS" if ok else "FAIL", output / "manifest.json")
    return manifest["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
