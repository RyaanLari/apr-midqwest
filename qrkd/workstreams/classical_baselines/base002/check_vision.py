"""Check finished BASE-002 MNIST predictions, pairing and P1 development selection."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import sha256
from qrkd.comparative_design import KD, R1, digest, registered_queue


def read(path):
    return json.loads(path.read_bytes())


def row(trial, phase, paired, source_hash, teacher_hash):
    folder = phase / trial.id
    path = folder / "receipt.json"
    if not path.exists():
        return None
    record = read(path)
    retry_name = "retry-checkpoint-sharing" if trial.phase == "compute" else "retry-ridge-keypath"
    retry = folder / retry_name / "receipt.json"
    if retry.exists():
        original = record
        error = original["error"] or ""
        eligible = (("WinError" in error and "training_io.py" in error) if trial.phase == "compute" else
                    (trial.family == "feature_match" and original["steps"] == 0
                     and "KeyError: 'calibration_ridge'" in error))
        if original["status"] != "failed" or not eligible:
            raise ValueError("A technical retry must retain the exact original technical failure")
        folder = retry.parent
        record = read(retry)
        if record["trial"] != original["trial"]:
            raise ValueError("A technical retry changed the failed trial slot or seed")
        record["technical_retry"] = retry_name
        record["prior_attempt_wall_s"] = original["active_wall_s"]
        record["prior_attempt_cpu_s"] = original["active_cpu_s"]
        record["prior_attempt_steps"] = original["steps"]
        record["active_wall_s"] += original["active_wall_s"]
        record["active_cpu_s"] += original["active_cpu_s"]
        record["current_attempt_model_wall_s"] += original["current_attempt_model_wall_s"]
    if record["teacher_sha256"] != teacher_hash or record["input_ids_sha256"] != source_hash:
        raise ValueError(f"Trial escaped common teacher/data identity: {trial.id}")
    if record["status"] != "complete":
        return record
    result, setup = record["development"], read(folder / "setup.json")["setup"]
    step_log = [json.loads(line) for line in (folder / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    completed = {step["step"] for step in step_log}
    if (record["steps"] != 128 or completed != set(range(1, 129))
            or sha256(folder / "student.latest.pt") != record["checkpoint_sha256"]):
        raise ValueError(f"Unexpected completed optimizer record or checkpoint: {trial.id}")
    observed = setup["initialization_sha256"], setup["schedule_sha256"]
    if paired.setdefault(trial.seed, observed) != observed:
        raise ValueError(f"Trial escaped matched initialization or update tape: {trial.id}")
    if (result["development_ids_sha256"] != source_hash["dev"] or result["examples"] != 2048
            or result["accuracy"] != result["correct"] / result["examples"]):
        raise ValueError(f"Trial escaped the exact development denominator or ID roster: {trial.id}")
    return record


def same_kernel_trajectories(records, phase, seeds):
    result = []
    for slot in range(6):
        for seed in seeds:
            dense = records.get(("development", R1, slot, seed))
            trig = records.get(("development", "trig_r1", slot, seed))
            if any(row is None or row["status"] != "complete" for row in (dense, trig)):
                continue
            def losses(row):
                path = phase / row["job_id"] / "progress.jsonl"
                tape = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                return {event["step"]: event["losses"] for event in tape}
            a, b = losses(dense), losses(trig)
            keys = ("task", "output_kd", "relation", "objective")
            maximum = {key: max(abs(a[step][key] - b[step][key]) for step in a) for key in keys}
            result.append({"slot": slot, "seed": seed, "dense_correct": dense["development"]["correct"],
                           "trig_correct": trig["development"]["correct"],
                           "same_final_tensor_digest": dense["end_model_sha256"] == trig["end_model_sha256"],
                           "max_abs_train_term_difference": maximum})
    return result


def summary(artifact_root, analyze_phase, design):
    phase = artifact_root / analyze_phase
    teacher = read(artifact_root / "teacher-receipt.json")
    manifest = read(artifact_root / "prepared-inputs.json")
    plan = registered_queue(design, analyze_phase)
    seeds = design["development_seeds"]
    matched = {}
    records = {}
    for trial in plan:
        record = row(trial, phase, matched, manifest["inputs"]["id_hashes"], teacher["model_sha256"])
        if record is not None:
            records[(trial.group, trial.family, trial.slot, trial.seed)] = record
    groups = {
        "C01": ([KD], [R1]),
        "C02": (["linear", "trig_r1"], [R1, "first_wire_hs_r1"]),
    }
    out = {}
    for question, (reference, candidate) in groups.items():
        options = [range(6) if question == "C01" else design["trial_policy"]["portfolio"]["slots"]] * 2
        names = ("KD", "R1") if question == "C01" else ("classical", "quantum")
        cells = []
        picks = []
        for scope, families, slots in zip(names, (reference, candidate), options):
            group = "development" if analyze_phase == "trial" else f"{question}-{scope}"
            candidates, unstarted = [], []
            for family in families:
                for slot in slots:
                    rows = [records.get((group, family, slot, seed)) for seed in seeds]
                    if any(r is None for r in rows):
                        unstarted.append([family, slot])
                        continue
                    if any(row["status"] != "complete" for row in rows):
                        candidates.append({"family": family, "slot": slot, "eligible": False,
                                           "statuses": [row["status"] for row in rows]})
                        continue
                    dev = [row["development"] for row in rows]
                    candidates.append({"family": family, "slot": slot, "eligible": True,
                                       "two_seed_mean_accuracy": statistics.mean(row["accuracy"] for row in dev),
                                       "two_seed_correct": {str(seed): row["correct"] for seed, row in zip(seeds, dev)},
                                       "total_active_wall_s": sum(row["active_wall_s"] for row in rows)})
            eligible = [row for row in candidates if row["eligible"]]
            pick = min(eligible, key=lambda row: (-row["two_seed_mean_accuracy"], row["slot"], row["family"])) if (
                eligible and not unstarted) else None
            picks.append(pick)
            cells.append({"scope": scope, "family_slots": candidates, "pending_family_slots": unstarted,
                          "selected_registered_configuration": pick})
        reference_pick, candidate_pick = picks
        effects = None
        if all(picks):
            effects = {str(seed): (
                candidate_pick["two_seed_correct"][str(seed)] - reference_pick["two_seed_correct"][str(seed)]) / 2048
                for seed in seeds}
        out[question] = {"matched_cells": cells, "paired_candidate_minus_reference": effects,
                         "mean_candidate_minus_reference": statistics.mean(effects.values()) if effects else None}
    if analyze_phase == "trial":
        families = defaultdict(list)
        for group, family, slot, seed in records:
            if seed != seeds[0] or (group, family, slot, seeds[1]) not in records:
                continue
            values = [records[(group, family, slot, k)] for k in seeds]
            if all(value["status"] == "complete" for value in values):
                families[family].append({"slot": slot,
                                         "accuracy": statistics.mean(value["development"]["accuracy"] for value in values)})
        out["descriptive_all_families"] = dict(families)
        policy = design["trial_policy"]
        out["descriptive_unequal_exploration"] = []
        for kind in ("generic", "quantum"):
            names = policy[f"{kind}_families"]
            available = sum(len(families[family]) for family in names)
            candidate = None
            if available == len(names)*6:
                menu = [{"family": name, **item} for name in names for item in families[name]]
                candidate = min(menu, key=lambda row: (-row["accuracy"], row["slot"], row["family"]))
            out["descriptive_unequal_exploration"].append({"registry": kind, "families": len(names),
                                                          "eligible_family_slots": available, "best": candidate})
        out["same_original_R1_backend_trajectories"] = same_kernel_trajectories(records, phase, seeds)
    setup_log = artifact_root / ("compute-retry-process-cost.jsonl" if analyze_phase == "compute"
                       else "feature-match-retry-process-cost.jsonl")
    retry_loads = [json.loads(line) for line in setup_log.read_text(encoding="utf-8").splitlines()] if (
        setup_log.exists()) else []
    retry_setup_wall = sum(item["wall_s"] for item in retry_loads)
    retry_setup_cpu = sum(item["cpu_s"] for item in retry_loads)
    phase_summary = read(phase / "summary.json")
    cold_common = phase_summary["common_preparation"]["measured_shared_wall_s"] + retry_setup_wall
    cold_common_cpu = phase_summary["common_preparation"]["measured_shared_cpu_s"] + retry_setup_cpu
    if analyze_phase == "compute":
        for question, arm_names in (("C01", ("KD", "R1")), ("C02", ("classical", "quantum"))):
            stages = []
            for arm in arm_names:
                group = f"{question}-{arm}"
                within = {str(seed): [row for (key, _, _, key_seed), row in records.items()
                                      if key == group and key_seed == seed] for seed in seeds}
                total_cold = cold_common + sum(row["active_wall_s"] for rows in within.values() for row in rows)
                stages.append({"scope": arm, "seed_active_training_wall_s": {
                    seed: sum(row["current_attempt_model_wall_s"] for row in items) for seed, items in within.items()},
                    "total_cold_wall_s": total_cold,
                    "remaining_wall_s": max(0, phase_summary["limit_wall_s"]-total_cold),
                    "training_updates": sum(row["steps"] for values in within.values() for row in values),
                    "jobs": sum(len(values) for values in within.values())})
            first, second = stages
            def ratio(a, b):
                return max(a, b) / min(a, b) if min(a, b) > 0 else None
            seed_ratios = {str(seed): ratio(first["seed_active_training_wall_s"][str(seed)],
                                            second["seed_active_training_wall_s"][str(seed)]) for seed in seeds}
            overall = ratio(first["total_cold_wall_s"], second["total_cold_wall_s"])
            ratios = [*seed_ratios.values(), overall]
            out[question]["compute_budget"] = {"arms": stages, "seed_active_training_wall_ratios": seed_ratios,
                                                "aggregate_cold_wall_ratio": overall,
                                                "strict_spend_match": all(x is not None and x <= 1.05 for x in ratios)
                                                and all(a["jobs"] == 12 for a in stages)}
    failed_initial = sum("technical_retry" in row for row in records.values())
    charged_initial_wall = sum(row.get("prior_attempt_wall_s", 0.0) for row in records.values())
    charges = []
    for name in sorted({row["trial"]["family"] for row in records.values()}):
        members = [row for row in records.values() if row["trial"]["family"] == name]
        charges.append({"family": name, "recorded": len(members),
                        "complete": sum(row["status"] == "complete" for row in members),
                        "active_wall_s": sum(row["active_wall_s"] for row in members),
                        "active_cpu_s": sum(row["active_cpu_s"] for row in members),
                        "method_fit_active_wall_s": sum(row["fit_transform"].get("active_wall_s",0) for row in members),
                        "optimizer_steps": sum(row["steps"] for row in members)})
    return {"phase": analyze_phase, "preserved_technical_failure_count": failed_initial,
            "preserved_technical_failure_active_wall_s": charged_initial_wall,
            "additional_retry_setup_wall_s": retry_setup_wall,
            "all_costed_optimizer_attempts": sum(r["steps"] + r.get("prior_attempt_steps",0) for r in records.values()),
            "common_active_cost": {"wall_s": cold_common, "cpu_s": cold_common_cpu},
            "total_measured_worker_wall_s": cold_common + sum(r["active_wall_s"] for r in records.values()),
            "family_device_charges": charges, "scheduled_jobs": len(plan), "recorded_jobs": len(records),
            "statuses": {status: sum(r["status"] == status for r in records.values())
                         for status in sorted({r["status"] for r in records.values()})},
            "development_only": True, "split_id_hashes": manifest["inputs"]["id_hashes"],
            "teacher_sha256": teacher["model_sha256"], "paired_identities": {
                str(seed): {"initialization_sha256": a, "schedule_sha256": b}
                for seed, (a, b) in matched.items()}, "comparisons": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("trial", "compute"), required=True)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    design = read(ROOT / "workstreams/reviewer/proto001/design.json")
    result = summary(args.output, args.phase, design)
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.save:
        args.save.write_text(data, encoding="utf-8")
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
