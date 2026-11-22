"""Assert the frozen real run and fresh continuation produced identical state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import read_json, sha256, write_json
from qrkd.training_io import assert_state_equal, read_checkpoint


def records(path):
    parsed = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            row.pop("wall_seconds")
            parsed[row["step"]] = row
    return parsed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--uninterrupted", type=Path, required=True)
    cli.add_argument("--resumed", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    original = read_json(args.uninterrupted / "manifest.json")
    replay = read_json(args.resumed / "manifest.json")
    if (original["exit_code"], replay["exit_code"]) != (0, 0):
        raise ValueError("Both manifest processes must have finished successfully.")
    completed = original["details"]["completed_step"]
    resumed_from = replay["details"]["resume"]["step"]
    final = f"student_{completed:06d}.pt"
    expected = read_checkpoint(args.uninterrupted / final)
    actual = read_checkpoint(args.resumed / final)
    assert_state_equal(actual, expected)
    before = records(args.uninterrupted / "train.jsonl")
    after = records(args.resumed / "train.jsonl")
    if after != {k: v for k, v in before.items() if k > resumed_from}:
        raise ValueError("Replay training IDs, tuples, metric values or backend metadata differ.")
    write_json(args.output, {
        "resumed_from_step": resumed_from, "verified_steps": list(after),
        "student_model_fingerprint": expected["model_fingerprint"],
        "equal_state_fields": list(expected), "both_teachers_fixed": (
            original["details"]["teacher_unchanged"] and replay["details"]["teacher_unchanged"]
        ),
        "teacher_sha256": original["details"]["teacher"]["sha256"],
        "checkpoint_sha256": [sha256(args.uninterrupted / final), sha256(args.resumed / final)],
        "manifest_sha256": [sha256(args.uninterrupted / "manifest.json"), sha256(args.resumed / "manifest.json")],
        "command_argv": [sys.executable, "-B", "-X", "utf8", *sys.argv],
    })


if __name__ == "__main__":
    main()
