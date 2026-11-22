#!/usr/bin/env python3
"""Run or compare controlled distillation trajectories."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qrkd.training_io import assert_state_equal, read_checkpoint
from qrkd.training_vision import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    train = subparsers.add_parser("run")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--vision-root", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--teacher-checkpoint", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--stop-step", type=int)
    compare = subparsers.add_parser("compare")
    compare.add_argument("--expected", type=Path, required=True)
    compare.add_argument("--actual", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        return run(args)
    expected = read_checkpoint(args.expected)
    actual = read_checkpoint(args.actual)
    assert_state_equal(actual, expected)
    print(json.dumps({"step": actual["step"], "checkpoint_states_bitwise_equal": True,
                      "model_fingerprint": actual["model_fingerprint"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
