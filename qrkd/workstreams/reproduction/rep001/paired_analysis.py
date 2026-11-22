"""Summarize registered epoch-ten endpoints for a single named REP-001 population."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

from scipy.stats import t

from .queue import CONFIG, trials


def digest_field(row, name):
    value = row[name]
    if not isinstance(value, str) or re.fullmatch("[a-f0-9]{64}", value) is None:
        raise ValueError(f"Invalid SHA-256 {name} in {row['trial_id']}")
    return value


def summarize(records, population, config):
    jobs = {job["trial_id"]: job for job in trials(config)}
    found, row_inputs = {}, {}
    for row in records:
        if row["population"] != population:
            raise ValueError("Input must contain one explicitly requested population")
        trial = row["trial_id"]
        if trial not in jobs or trial in found or row["epoch"] != config["epochs"]:
            raise ValueError(f"Unknown, repeated, or nonterminal endpoint: {trial}")
        job = jobs[trial]
        dataset = job["dataset"]
        count, correct = row["examples"], row["correct"]
        if type(count) is not int or type(correct) is not int or not 0 <= correct <= count or count <= 0:
            raise ValueError(f"Invalid example count for {trial}")
        if population == "development" and count != job["dev_count"]:
            raise ValueError("Incomplete development partition")
        if population == "training" and count != job["train_count"]:
            raise ValueError("Incomplete epoch-ten training partition")
        digest_field(row, "endpoint_sha256")
        split = digest_field(row, "population_sha256")
        if row_inputs.setdefault(dataset, (count, split)) != (count, split):
            raise ValueError("Population mismatch across registered jobs")
        if job["role"] == "student":
            digest_field(row, "initial_state_sha256")
            if job["name"] != "scratch":
                digest_field(row, "teacher_state_sha256")
        found[trial] = row
    by_dataset = {}
    for dataset in config["datasets"]:
        by_method = {}
        for trial, row in found.items():
            job = jobs[trial]
            if job["dataset"] == dataset:
                by_method.setdefault(job["name"], {})[job["student_seed"]] = (row, 100*row["correct"]/row["examples"])
        summaries = {}
        for name, members in by_method.items():
            values = [score for row, score in members.values()]
            summaries[name] = {"n": len(values), "mean_accuracy_pct": mean(values),
                               "sample_sd_pp": stdev(values) if len(values) >= 2 else None,
                               "accuracy_pct_by_seed": {str(s): pair[1] for s, pair in members.items()}}
        contrasts = {}
        for name in ("qrkd_full_r1", "qrkd_full_r2"):
            differences = {}
            magnitudes = [1.0]
            for seed in config["student_seeds"]:
                if seed not in by_method.get(name, {}) or seed not in by_method.get("rkd", {}):
                    continue
                a, accuracy_a = by_method[name][seed]
                b, accuracy_b = by_method["rkd"][seed]
                for key in ("initial_state_sha256", "teacher_state_sha256", "population_sha256"):
                    if a[key] != b[key]:
                        raise ValueError(f"Inconsistent pairing: {name} vs RKD for {dataset}, seed={seed}, {key}")
                differences[seed] = 100*(a["correct"]-b["correct"])/a["examples"]
                magnitudes.extend((abs(accuracy_a), abs(accuracy_b)))
            values = list(differences.values())
            n = len(values)
            avg = mean(values) if n else None
            sd = stdev(values) if n >= 2 else None
            interval = None
            decision = None
            decision_interval = tolerance = None
            if n == len(config["student_seeds"]):
                radius = float(t.ppf(1-.05/(2*4), n-1))*sd/math.sqrt(n)
                interval = [avg-radius, avg+radius]
                tolerance = 16*math.ulp(max(*magnitudes, *map(abs,interval)))
                decision_interval = [1. if abs(v-1.) <= tolerance else v for v in interval]
                if population == "replication_bucket":
                    decision = ("above_material_threshold" if decision_interval[0] > 1 else
                                "below_material_threshold" if decision_interval[1] < 1 else "unresolved")
            contrasts[name + "_minus_rkd"] = {
                "n_paired_seeds": n, "differences_pp": differences, "mean_pp": avg, "sample_sd_pp": sd,
                "bonferroni_paired_interval_pp": interval, "materiality_decision": decision,
                "decision_interval_pp": decision_interval, "boundary_tolerance_pp": tolerance,
            }
        by_dataset[dataset] = {"methods": summaries, "contrasts": contrasts}
    return {"protocol_id": config["protocol_id"], "population": population, "registered_jobs": len(jobs),
            "epoch10_endpoints": len(found), "unavailable_trial_ids": [j for j in jobs if j not in found],
            "datasets": by_dataset}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", type=Path, help="JSON array of normalized scored endpoints")
    parser.add_argument("population", choices=("development", "training", "replication_bucket", "official_test_full"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(json.loads(args.rows.read_bytes()), args.population, json.loads(CONFIG.read_bytes()))
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
