#!/usr/bin/env python3
"""Execute the frozen, train/dev-only REP-001 vision queue on local resources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from qrkd.cli import git_info, write_json
from qrkd.training_io import json_hash
from qrkd.training_vision import hashlib_text
from qrkd.vision_trial import ResidentVision
from qrkd.vision_trial_cache import load_teacher_cache
from qrkd.vision_trial_runner import MODULES, append, inputs, lock, profile, run_trial, setup, utc

QUEUE_PIN = "37bc1d2046666372964db1931c0e6165dd8b165b"
QUEUE_CONFIG = "configs/experiments/rep_vision_queue_v1.json"
QUEUE_CODE = "workstreams/reproduction/rep001/queue.py"
QUEUE_PROTOCOL = "research/protocols/REP-001-V1.md"
SPLIT_HASHES = {
    "mnist": {"train":"5aa66f8f888ca1b97bd8b5c682576e3f55870c9e914f54c80721330e394d988f",
              "dev":"da41b54588aa8d492611c001d7867a26058a64efc7f2122b7d830afdffb110fe"},
    "cifar10":{"train":"76e3ffdc4bbd3760e7259930bed91d3bd20e411322fe576d476a6e0c9f934006",
               "dev":"eef5fcee03e539569230d9fbabf8038fbd0c086dc18701313a2cf1a9055c8b8c"},
}


def frozen_jobs():
    files = {
        path:subprocess.check_output(["git", "show", f"{QUEUE_PIN}:{path}"], cwd=ROOT, timeout=10)
        for path in (QUEUE_CONFIG, QUEUE_CODE, QUEUE_PROTOCOL)
    }
    namespace = {"__name__":"rep001_frozen_queue", "__file__":str(ROOT / QUEUE_CODE)}
    exec(compile(files[QUEUE_CODE], QUEUE_CODE, "exec"), namespace)
    jobs = list(namespace["trials"](json.loads(files[QUEUE_CONFIG])))
    return jobs, {"commit":QUEUE_PIN, "files_sha256":{p:hashlib.sha256(b).hexdigest() for p,b in files.items()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--vision-root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--mode", required=True, choices=("teachers", "students", "all", "profile"))
    cli.add_argument("--stop-file", type=Path)
    cli.add_argument("--wall-minutes", type=float, default=480)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--trial", action="append")
    args = cli.parse_args()
    if not 0 < args.wall_minutes <= 480:
        cli.error("Wall allocation must be in (0, 480] minutes.")
    jobs, queue = frozen_jobs()
    if args.mode in ("teachers", "profile"):
        jobs = [c for c in jobs if c["role"] == "teacher"]
    elif args.mode == "students":
        jobs = [c for c in jobs if c["role"] == "student"]
    if args.trial:
        wanted = set(args.trial)
        jobs = [c for c in jobs if c["trial_id"] in wanted]
        if {c["trial_id"] for c in jobs} != wanted:
            cli.error("Trial selection differs from the chosen frozen queue stage.")
    device = torch.device("cuda", 0)
    source_hashes = {name:hashlib_text(ROOT / name) for name in MODULES}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status = out / "queue_status.json"
    started = time.monotonic()
    deadline = started + args.wall_minutes * 60
    with lock(out / ".queue.lock"):
        write_json(status, {"status":"running", "pid":os.getpid(), "mode":args.mode,
                            "started_at":utc(), "available_registered_trials":len(jobs), "sources":source_hashes,
                            "frozen_queue":queue, "code":git_info(ROOT)})
        print(f"pid={os.getpid()} queue={out} mode={args.mode}", flush=True)
        try:
            data_by_corpus = {}
            archived = {}
            failures = 0
            visited = []
            setup(device, args.threads)
            write_json(out / "frozen_job_list.json", {"queue":queue, "jobs":frozen_jobs()[0]})
            for config in jobs:
                if time.monotonic() >= deadline or (args.stop_file is not None and args.stop_file.exists()):
                    break
                split_name = config["dataset"]
                if split_name not in data_by_corpus:
                    dataset = ResidentVision.load(split_name, args.vision_root, device)
                    split, contract = inputs(config, dataset, source_hashes)
                    if {key:json_hash(ids) for key,ids in split.items()} != SPLIT_HASHES[split_name]:
                        raise ValueError(f"Independent {split_name} train/dev assignment does not match.")
                    data_by_corpus[split_name] = dataset, split, contract
                dataset, split, contract = data_by_corpus[split_name]
                profile_path = out / f"profile-{split_name}.json"
                if args.mode in ("teachers", "profile", "all") and config["role"] == "teacher" and not profile_path.exists():
                    measurement = profile(config, dataset, split, device, profile_path)
                    measurement["median_warm_seconds"] = statistics.median(measurement["seconds"][1:])
                    measurement.update({"runtime":torch.__version__, "device":torch.cuda.get_device_name(),
                                        "pid":os.getpid(), "frozen_queue":queue, "recorded_at":utc(),
                                        "scope":"Throwaway real-data gradient steps for resources; no retained weights or scores."})
                    write_json(profile_path, measurement)
                    print(f"pid={os.getpid()} profile={split_name} warm_batch_s={measurement['median_warm_seconds']:.5f}", flush=True)
                if args.mode == "profile":
                    continue
                cache, teacher = None, None
                if config["role"] == "student":
                    teacher = out / f"rep001-v1-{split_name}-teacher-{config['teacher_seed']}" / "teacher.pt"
                    if not teacher.is_file():
                        raise ValueError(f"Missing complete registered teacher: {teacher}")
                    active = any(mod != "task" and value for mod,value in config["weights"].items())
                    if active and split_name not in archived:
                        archive_path = out / f"frozen_teacher_cache_{split_name}.pt"
                        print(f"pid={os.getpid()} loading frozen teacher cache {archive_path}", flush=True)
                        cache_started = time.perf_counter()
                        archive = load_teacher_cache(archive_path, teacher, dataset, split["train"], contract, config, device)
                        write_json(out / f"frozen_teacher_cache_{split_name}.json", {
                            **archive[2], "elapsed_seconds":time.perf_counter()-cache_started, "pid":os.getpid(),
                        })
                        archived[split_name] = archive
                    if active:
                        cache = archived[split_name]
                result = run_trial(config, dataset, split, contract, source_hashes, queue, out, device,
                                   teacher_path=teacher, cache_bundle=cache, deadline=deadline, stop_file=args.stop_file)
                visited.append({"trial_id":config["trial_id"], "status":result, "utc":utc()})
                append(out / "queue_events.jsonl", visited[-1])
                if result == "failed":
                    failures += 1
                    # Continue at the next comparable trial; preserve the failure for investigation.
                    if config["role"] == "teacher":
                        break
                    torch.cuda.empty_cache()
                if result == "checkpointed":
                    break
            state = "failed" if failures else ("succeeded" if args.mode == "profile" or len(visited) == len(jobs) else "checkpointed")
            write_json(status, {"status":state, "pid":os.getpid(), "mode":args.mode,
                                "visited":visited, "available_registered_trials":len(jobs), "failure_count":failures,
                                "finished_at":utc(), "wall_seconds":time.monotonic()-started,
                                "exit_code":int(bool(failures)), "frozen_queue":queue, "sources":source_hashes,
                                "recovery":"Same arguments and output directory; remove a requested stop marker or use a fresh path."})
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc()
            write_json(status, {"status":"failed", "pid":os.getpid(), "mode":args.mode,
                                "failure":f"{type(error).__name__}: {error}", "finished_at":utc(), "exit_code":1,
                                "frozen_queue":queue, "sources":source_hashes})
            return 1
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
