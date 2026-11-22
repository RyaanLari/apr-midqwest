"""Collect verified epoch-ten train/dev metrics from REP-001 receipts without loading model weights."""
import argparse
import hashlib
import json
from pathlib import Path

from .paired_analysis import summarize
from .queue import CONFIG, ROOT, trials


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    return digest(path.read_bytes())


def compact_hash(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode("utf-8"))


def checked_json(directory, filename, receipt):
    data = (directory / filename).read_bytes()
    if digest(data) != receipt["artifacts_sha256"][filename]:
        raise ValueError(f"Artifact digest mismatch: {directory.name}/{filename}")
    return json.loads(data)


def read_trial(job, folder, audit):
    receipt_path = folder / "manifest.json"
    if not receipt_path.exists():
        status_path = folder / "status.json"
        status = json.loads(status_path.read_bytes()) if status_path.exists() else {"status":"queued"}
        return {"trial_id":job["trial_id"], "status":status}, []
    receipt = json.loads(receipt_path.read_bytes())
    state = receipt["status"]
    overview = {"trial_id":job["trial_id"], "status":state, "manifest_sha256":hash_file(receipt_path),
                "exit_code":receipt["exit_code"], "resources":receipt["resources"], "failure":receipt["failure"]}
    if state != "succeeded":
        return overview, []
    if (job != checked_json(folder, "resolved_config.json", receipt) or
        receipt["config_sha256"] != compact_hash(job) or receipt["trial_id"] != job["trial_id"] or
        receipt["queue"]["commit"] != "37bc1d2046666372964db1931c0e6165dd8b165b"):
        raise ValueError(f"Trial config differs from registration: {folder.name}")
    data = checked_json(folder, "dataset.json", receipt)
    history = checked_json(folder, "epochs.json", receipt)
    d = receipt["details"]
    expected_steps = job["epochs"] * job["train_count"] // job["batch_size"]
    if len(history) != job["epochs"] or d["completed_step"] != expected_steps or d["completed_epochs"] != job["epochs"]:
        raise ValueError(f"Incomplete registered epochs: {folder.name}")
    record = d["final_checkpoint"]
    path = folder / record["path"]
    if hash_file(path) != record["sha256"] or receipt["artifacts_sha256"][record["path"]] != record["sha256"]:
        raise ValueError(f"Endpoint SHA-256 mismatch: {folder.name}")
    rows = []
    for population, key, metrics in (("training", "train", d["final_full_train"]),
                                      ("development", "dev", history[-1]["dev"])):
        summary = audit["train" if key == "train" else "development"]
        if compact_hash(data["split"][key]) != summary["sorted_ids_compact_json_sha256"]:
            raise ValueError(f"Split differs from independent split digest: {folder.name}/{key}")
        if (data["class_counts"][key] != summary["counts_by_numeric_class"] or
            metrics["examples"] != summary["rows"] or
            abs(metrics["accuracy"] - metrics["correct"]/metrics["examples"]) > 1e-12):
            raise ValueError(f"Population count or hit arithmetic differs: {folder.name}/{key}")
        cache = d["teacher_cache"]
        rows.append({
            "trial_id":job["trial_id"], "population":population, "examples":metrics["examples"],
            "correct":metrics["correct"], "total_nll":metrics["total_nll"], "mean_nll":metrics["mean_nll"],
            "epoch":d["completed_epochs"], "endpoint_sha256":record["sha256"],
            "initial_state_sha256":d["initial_fingerprint"], "teacher_state_sha256":cache["teacher_sha256"] if cache else None,
            "population_sha256":summary["sorted_ids_compact_json_sha256"],
        })
    overview.update({"steps":expected_steps, "epochs":len(history), "checkpoint":record,
                     "initial_state_sha256":d["initial_fingerprint"], "finished_at":receipt["finished_at"],
                     "started_at":receipt["started_at"], "draw_digest":d["draw_digest"],
                     "mean_epoch_train_seconds":sum(e["train_wall_seconds"] for e in history)/len(history)})
    return overview, rows


def collect(directory):
    config = json.loads(CONFIG.read_bytes())
    audit = json.loads((ROOT / "research/evidence/REP-001-V1-inputs.json").read_bytes())
    jobs = list(trials(config))
    receipts, rows = [], {"training":[], "development":[]}
    paired_inputs, corpus_teachers, paired_draws = {}, {}, {}
    for job in jobs:
        overview, metrics = read_trial(job, directory/job["trial_id"], audit["datasets"][job["dataset"]])
        receipts.append(overview)
        for row in metrics:
            rows[row["population"]].append(row)
        if not metrics:
            continue
        if job["role"] == "teacher":
            corpus_teachers[job["dataset"]] = metrics[0]["endpoint_sha256"]
        else:
            key = job["dataset"], job["student_seed"]
            initial = metrics[0]["initial_state_sha256"]
            if paired_inputs.setdefault(key, initial) != initial:
                raise ValueError(f"Mismatched paired initial student state: {key}")
            tuples = overview["draw_digest"]
            if paired_draws.setdefault(key, tuples) != tuples:
                raise ValueError(f"Mismatched registered draw stream: {key}")
            if job["name"] != "scratch" and metrics[0]["teacher_state_sha256"] != corpus_teachers.get(job["dataset"]):
                raise ValueError(f"Mismatched frozen teacher for {job['trial_id']}")
    return {"queue_root":str(directory), "trial_status":receipts, "normalized_rows":rows,
            "analysis":{pop:summarize(data,pop,config) for pop,data in rows.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("queue_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = collect(args.queue_root)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
