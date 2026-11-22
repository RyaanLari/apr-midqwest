"""Verify paired REP-001 first-seed artifacts and request the registered GPU handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


SEED = 327061
CORPORA = {"mnist": (8590, 5024), "cifar10": (7030, 5008)}
ARMS = ("rkd", "qrkd_full_r1", "qrkd_full_r2")
QUEUE_PIN = "37bc1d2046666372964db1931c0e6165dd8b165b"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def trial_path(root, corpus, arm):
    return root / f"rep001-v1-{corpus}-{arm}-{SEED}"


def request_pause(root, pid):
    registry = read(root / "queue_status.json")
    if registry["status"] != "running" or registry["pid"] != pid or registry["frozen_queue"]["commit"] != QUEUE_PIN:
        raise ValueError("REP handoff does not match the running frozen supervisor.")
    for corpus, (steps, _) in CORPORA.items():
        for arm in ARMS[1:]:
            report = trial_path(root, corpus, arm) / "status.json"
            if not report.is_file():
                raise ValueError(f"Registered handoff boundary pending: {corpus}/{arm}.")
            status = read(report)
            if status["status"] != "succeeded" or status["completed_step"] != steps or status["exit_code"] != 0:
                raise ValueError(f"Registered handoff boundary pending: {corpus}/{arm}.")
    with (root / "pause.request").open("x", encoding="utf-8") as marker:
        json.dump({"requested_at": datetime.now(timezone.utc).isoformat(), "supervisor_pid": pid,
                   "boundary": "all four first-seed full-fidelity R1/R2 corpus endpoints succeeded"},
                  marker)
        marker.write("\n")


def verify_trial(root, corpus, arm):
    path = trial_path(root, corpus, arm)
    steps, examples = CORPORA[corpus]
    manifest_path = path / "manifest.json"
    manifest = read(manifest_path)
    config = read(path / "resolved_config.json")
    dataset = read(path / "dataset.json")
    epochs = read(path / "epochs.json")
    details = manifest["details"]
    status = read(path / "status.json")
    if (manifest["status"] != "succeeded" or status["status"] != "succeeded" or
            manifest["exit_code"] != 0 or status["exit_code"] != 0 or
            details["completed_epochs"] != 10 or details["completed_step"] != steps or
            len(epochs) != 10 or epochs[-1]["step"] != steps or epochs[-1]["dev"]["examples"] != examples):
        raise ValueError(f"Incomplete ten-epoch development endpoint: {path.name}.")
    if (manifest["queue"]["commit"] != QUEUE_PIN or config["confirmation_access"] != "disabled" or
            dataset["source_partition"] != "official train"):
        raise ValueError(f"Unexpected scientific protocol or data scope: {path.name}.")
    for file, expected in manifest["artifacts_sha256"].items():
        if digest(path / file) != expected:
            raise ValueError(f"Manifest digest mismatch: {path.name}/{file}.")
    cache = details["teacher_cache"]
    teacher = root / f"rep001-v1-{corpus}-teacher-{config['teacher_seed']}" / "teacher.pt"
    if digest(teacher) != cache["teacher_sha256"]:
        raise ValueError(f"Frozen teacher artifact mismatch: {path.name}.")
    if details["draw_digest"] != epochs[-1]["draw_digest"]:
        raise ValueError(f"Reported cumulative identity mismatch: {path.name}.")
    invariant_config = {key:value for key, value in config.items() if key not in {"trial_id", "name", "weights", "kernel"}}
    invariant_config["weights"] = {key:value for key,value in config["weights"].items() if key != "relation"}
    invariant_config["kernel"] = {key:value for key,value in config["kernel"].items() if key != "repetitions"}
    invariants = {
        "paired_config": invariant_config, "architecture": details["architecture"],
        "initial_fingerprint": details["initial_fingerprint"], "data_contract": dataset["data_contract"],
        "dataset_sha256": manifest["artifacts_sha256"]["dataset.json"], "teacher_sha256": cache["teacher_sha256"],
        "teacher_fingerprint": cache["teacher_fingerprint"], "teacher_cache_sha256": cache["file_sha256"],
        "cumulative_epoch_draws": [row["draw_digest"] for row in epochs],
        "sources": manifest["sources"],
    }
    record = {
        "trial": path.name, "pid": manifest["pid"], "started_at": manifest["started_at"],
        "finished_at": manifest["finished_at"], "manifest_sha256": digest(manifest_path),
        "final_checkpoint": details["final_checkpoint"], "student_fingerprint": details["current_model_fingerprint"],
        "kernel": config["kernel"], "relation_weight": config["weights"]["relation"],
        "final_development": epochs[-1]["dev"], "final_full_train": details["final_full_train"],
        "train_steps": steps, "train_loop_seconds": sum(row["train_wall_seconds"] for row in epochs),
        "resources": manifest["resources"], "epochs_sha256": manifest["artifacts_sha256"]["epochs.json"],
    }
    return invariants, record


def summarize(root):
    corpora = {}
    for corpus in CORPORA:
        matched, arms = None, {}
        for arm in ARMS:
            invariants, result = verify_trial(root, corpus, arm)
            if matched is None:
                matched = invariants
            elif invariants != matched:
                raise ValueError(f"Matched config, initialization, teacher, data or draw mismatch: {corpus}/{arm}.")
            arms[arm] = result
        baseline = arms["rkd"]["final_development"]
        deltas = {arm: {key: arms[arm]["final_development"][key] - baseline[key]
                        for key in ("correct", "accuracy", "mean_nll")}
                  for arm in ARMS[1:]}
        corpora[corpus] = {"paired_invariants": matched, "arms": arms, "delta_vs_rkd": deltas}
    return {"queue_source": QUEUE_PIN, "seed": SEED, "scope": "official train partition; paired development only",
            "corpora": corpora}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pause-pid", type=int, help="Request checkpointed exit at the four-arm boundary")
    action.add_argument("--receipt", type=Path, help="Write a matched scientific receipt after all endpoints")
    args = parser.parse_args()
    if args.pause_pid is not None:
        request_pause(args.queue, args.pause_pid)
        return
    output = summarize(args.queue)
    with args.receipt.open("x", encoding="utf-8") as target:
        json.dump(output, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
