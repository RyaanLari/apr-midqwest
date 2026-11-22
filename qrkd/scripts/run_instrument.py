#!/usr/bin/env python3
"""Run, verify, or replay the EXP-001 starter smoke instrumentation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qrkd import instrumentation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run")
    run.add_argument("--config", type=Path, default=ROOT / instrumentation.CONFIG)
    run.add_argument("--output", type=Path)
    run.add_argument("--timeout-seconds", type=float, default=30.0)
    replay = subcommands.add_parser("replay")
    replay.add_argument("original", type=Path)
    replay.add_argument("--output", type=Path)
    verify = subcommands.add_parser("verify")
    verify.add_argument("directory", type=Path)
    worker = subcommands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    if args.command == "_worker":
        return instrumentation.worker(args.directory)
    try:
        if args.command == "verify":
            manifest = instrumentation.verify(args.directory)
            print(json.dumps({"run_id": manifest["run_id"], "hashes_verified": True}))
            return 0
        if args.command == "replay":
            directory, manifest = instrumentation.run(
                ROOT, ROOT / instrumentation.CONFIG, args.output, 30.0, replay_from=args.original.resolve(),
            )
        else:
            if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
                parser.error("--timeout-seconds must be finite and positive")
            directory, manifest = instrumentation.run(ROOT, args.config.resolve(), args.output, args.timeout_seconds)
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    status = manifest["execution"]["status"]
    print(json.dumps({"manifest": str(directory / "manifest.json"), "status": status}))
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
