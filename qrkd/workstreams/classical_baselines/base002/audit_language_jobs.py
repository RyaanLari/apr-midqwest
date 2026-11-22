"""Audit scoped WikiText-2 training receipts and P1 paired search eligibility."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import sha256
from qrkd.comparative_design import KD, R1, registered_queue


def read(path):
    return json.loads(path.read_bytes())


def histories(path):
    if path.exists():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return []


def scores_close(a, b):
    return math.isclose(a, b, rel_tol=2e-14, abs_tol=2e-14)


def audit_job(root, trial, expected, study, dev_manifest, verify_bytes):
    directory = root / trial.id
    receipt = directory / "receipt.json"
    manifest = directory / "setup.json"
    if not receipt.exists():
        return None
    row = read(receipt)
    if row["trial"] != asdict(trial) or row["schedule_sha256"] != expected["schedule_sha256"]:
        raise ValueError(f"Trial or schedule outside the frozen registration: {trial.id}")
    if manifest.exists():
        identity = read(manifest)["identity"]
        if any(identity.get(k) != v for k, v in study.items()):
            raise ValueError(f"Job escaped common device, inputs or checkpoint: {trial.id}")
    else:
        identity = {}
    step_log = histories(directory / "progress.jsonl")
    endpoint = row["steps"]
    newest = {step["step"]: step for step in step_log}
    absent_steps = set(range(1, endpoint + 1)) - newest.keys()
    if absent_steps and (row["status"] != "failed" or absent_steps != {endpoint}):
        raise ValueError(f"Incomplete raw step records for a declared completed update: {trial.id}")
    owned = 0
    applied = 0
    for step, planned in enumerate(expected["scheduled_windows"][:endpoint], start=1):
        n = sum(w["end"] - w["first_owned"] for w in planned)
        owned += n
        if step in absent_steps:
            unjournaled_applied = row["applied_updates"] - applied
            if unjournaled_applied not in (0, 1):
                raise ValueError(f"Invalid terminal update accounting for {trial.id}")
            applied += unjournaled_applied
            row["unjournaled_terminal_update_claimed_in_failure_receipt"] = step
            continue
        event = newest[step]
        applied += bool(event["result"]["optimizer_applied"])
        if (event["result"]["valid_targets"] != n or event["owned_tokens_so_far"] != owned
                or event["applied_updates"] != applied):
            raise ValueError(f"Incorrect training-token or optimizer accounting for {trial.id} at {step}")
    if owned != row["owned_train_tokens"] or applied != row["applied_updates"]:
        raise ValueError(f"Trial counters differ from its realized step records: {trial.id}")
    if verify_bytes and row["checkpoint_sha256"] is not None:
        if sha256(directory / "student.latest.pt") != row["checkpoint_sha256"]:
            raise ValueError(f"Saved checkpoint byte identity mismatch: {trial.id}")
    if row["status"] == "complete":
        dev = row["development"]
        docs = dev["documents"]
        expected_docs = {row["document_id"]: row["tokens"] - 1 for row in dev_manifest["rows"] if row["tokens"] > 1}
        observed_docs = {row["id"]: row["owned_targets"] for row in docs}
        if len(observed_docs) != len(docs) or observed_docs != expected_docs:
            raise ValueError(f"Document-level scorer coverage differs from released material for {trial.id}")
        n = sum(item["owned_targets"] for item in docs)
        total = math.fsum(item["nll_sum"] for item in docs)
        if (endpoint != expected["logical_updates"] or owned != expected["owned_tokens"]
                or n != dev["valid_tokens"] or dev["owned_key_sha256"] != study["development_ownership_sha256"]
                or not scores_close(total, dev["total_nll"]) or not scores_close(total / n, dev["mean_nll"])
                or not scores_close(math.exp(total / n), dev["perplexity"])):
            raise ValueError(f"Development exact ownership or token-weighted arithmetic failed: {trial.id}")
    active_through_training = (row["active_wall_s"] if absent_steps else
                               newest.get(endpoint, {}).get("active_wall_s", 0.0))
    return row, identity.get("initialization_sha256"), active_through_training


def verify_pause_archive(folder, trial, pause, schedule):
    """Check that a closed administrative boundary can replay the exact frozen step."""
    from qrkd.training_io import read_checkpoint
    checkpoint = folder / "student.latest.pt"
    stored = read_checkpoint(checkpoint)
    step = pause["step"]
    planned_tokens = sum(window["end"] - window["first_owned"]
                         for group in schedule["scheduled_windows"][:step] for window in group)
    if (not 0 <= step <= schedule["logical_updates"] or stored["step"] != step
            or planned_tokens != pause["owned_train_tokens"] or planned_tokens != stored["owned_tokens"]
            or stored["applied_updates"] != pause["applied_updates"]
            or stored["identity"]["job_id"] != trial.id
            or stored["identity"]["schedule_sha256"] != schedule["schedule_sha256"]
            or not {"student", "optimizer", "scaler"} <= stored.keys()):
        raise ValueError(f"Scoped paused checkpoint identity/dose mismatch: {trial.id}")
    return {"checkpoint_sha256": sha256(checkpoint), "checkpoint_step": step,
            "checkpoint_consumed_fit_owners": planned_tokens,
            "checkpoint_accepted_updates": stored["applied_updates"]}


def analyze(output, phase_name, *, verify_bytes):
    design = read(ROOT / "workstreams/reviewer/proto001/design.json")
    plan = registered_queue(design, phase_name)
    phase = output / phase_name
    study = read(output / "study-identity.json")
    manifest = read(output / "study-manifest.json")
    raw_summary = read(phase / "summary.json")
    seeds = design["development_seeds"]
    recorded = {}
    initialized = {}
    trained_wall = {}
    unfinished_started_jobs = []
    for trial in plan:
        schedule = manifest["paired_schedules"][str(trial.seed)]
        observed = audit_job(phase, trial, schedule, study, manifest["development"], verify_bytes)
        if observed is None:
            folder = phase / trial.id
            if folder.exists():
                paused = histories(folder / "administrative-pauses.jsonl")
                steps = histories(folder / "progress.jsonl")
                if paused or steps:
                    last = max([*paused, *steps], key=lambda event: event["active_wall_s"])
                    item = {
                        "job_id": trial.id, "administrative_pauses": len(paused),
                        "last_retained_step": last["step"], "retained_active_wall_s": last["active_wall_s"],
                        "last_record_source": "administrative_pause" if last in paused else "progress",
                    }
                    if verify_bytes and last in paused:
                        item["verified_pause_archive"] = verify_pause_archive(folder, trial, last, schedule)
                    unfinished_started_jobs.append(item)
            continue
        row, init, wall = observed
        if init is not None and initialized.setdefault(trial.seed, init) != init:
            raise ValueError(f"Distinct paired initializations for seed {trial.seed}")
        if row["status"] == "complete":
            dev = manifest["development"]
            if row["development"]["valid_tokens"] != dev["owned_tokens"]:
                raise ValueError(f"Unexpected exact development owner count: {trial.id}")
        key = trial.group, trial.family, trial.slot, trial.seed
        recorded[key] = row
        trained_wall[key] = wall
    summary = {"scheduled_jobs": len(plan), "terminal_jobs": len(recorded), "phase": phase_name,
               "confirmed": False, "study": study, "development_valid_tokens": manifest["development"]["owned_tokens"],
               "run_status_counts": {s: sum(row["status"] == s for row in recorded.values())
                                     for s in sorted({row["status"] for row in recorded.values()})},
               "seed_initialization_sha256": {str(k): v for k, v in initialized.items()}, "primary": {}}
    summary["terminal_receipts"] = [{
        "job_id": row["job_id"], "status": row["status"], "trial": row["trial"],
        "steps": row["steps"], "applied_updates": row["applied_updates"],
        "owned_train_tokens": row["owned_train_tokens"], "active_wall_s": row["active_wall_s"],
        "active_cpu_s": row["active_cpu_s"], "checkpoint_sha256": row["checkpoint_sha256"],
        "development_mean_nll": row["development"]["mean_nll"] if row["development"] else None,
        "development_perplexity": row["development"]["perplexity"] if row["development"] else None,
    } for row in recorded.values()]
    summary["unfinished_started_jobs"] = unfinished_started_jobs
    summary["measured_terminal_trial_wall_s"] = sum(row["active_wall_s"] for row in recorded.values())
    summary["common_measured_worker_wall_s"] = raw_summary["common_wall_s_each_group"]
    study_groups = (
        ("C01", ("KD", "R1"), (KD,), (R1,), range(6)),
        ("C02", ("classical", "quantum"), ("linear", "trig_r1"), (R1, "first_wire_hs_r1"),
         design["trial_policy"]["portfolio"]["slots"]),
    )
    for question, groups, reference, candidate, slots in study_groups:
        arms, picks = [], []
        for short_group, families in zip(groups, (reference, candidate)):
            group = "development" if phase_name == "trial" else f"{question}-{short_group}"
            ceiling = raw_summary.get("group_wall_ceiling_s")
            exhausted = ceiling is not None and raw_summary["group_cold_wall_s"][group] >= ceiling
            pending, menu = [], []
            for family in families:
                for slot in slots:
                    entries = [recorded.get((group, family, slot, seed)) for seed in seeds]
                    result = {"family": family, "slot": slot,
                              "job_states": [r["status"] if r else "unlaunched_at_ceiling" if exhausted else "pending"
                                             for r in entries]}
                    if "pending" in result["job_states"]:
                        pending.append((family, slot))
                    if all(r is not None and r["status"] == "complete" for r in entries):
                        losses = [r["development"]["mean_nll"] for r in entries]
                        result.update({"mean_nll": statistics.mean(losses), "seed_nll": dict(zip(map(str, seeds),losses)),
                                       "seed_applied_updates": dict(zip(map(str, seeds),
                                                                       [r["applied_updates"] for r in entries]))})
                    menu.append(result)
            candidates = [m for m in menu if "mean_nll" in m]
            choice = min(candidates, key=lambda r: (r["mean_nll"], r["slot"], r["family"])) if (
                candidates and not pending) else None
            picks.append(choice)
            arm = {"group": group, "search": menu, "pending": pending, "selected": choice}
            if phase_name == "compute":
                arm["active_seed_s_through_last_recorded_update"] = {
                    str(seed): sum(v for (g, _, _, s), v in trained_wall.items() if g == group and s == seed)
                    for seed in seeds}
                arm["cold_wall_s"] = raw_summary["group_cold_wall_s"][group]
                arm["unused_wall_s"] = max(0, ceiling - arm["cold_wall_s"])
            arms.append(arm)
        paired = None
        if all(picks):
            paired = {str(seed): picks[0]["seed_nll"][str(seed)] - picks[1]["seed_nll"][str(seed)]
                      for seed in seeds}
        summary["primary"][question] = {"arms": arms, "NLL_reference_minus_candidate": paired,
                                       "mean_effect": statistics.mean(paired.values()) if paired else None}
        if phase_name == "compute":
            def cost_ratio(first, second):
                return max(first, second) / min(first, second) if min(first, second) > 0 else None
            left, right = arms
            key = "active_seed_s_through_last_recorded_update"
            seed_ratios = {str(seed): cost_ratio(left[key][str(seed)], right[key][str(seed)]) for seed in seeds}
            cold_ratio = cost_ratio(left["cold_wall_s"], right["cold_wall_s"])
            summary["primary"][question]["strict_realized_spend"] = {
                "per_seed_wall_ratio": seed_ratios, "cold_development_wall_ratio": cold_ratio,
                "terminal_paired_search": not any(arm["pending"] for arm in arms),
                "matched_at_1_05": paired is not None and all(
                    ratio is not None and ratio <= 1.05 for ratio in [*seed_ratios.values(), cold_ratio]),
            }
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--phase", choices=("trial", "compute"), required=True)
    ap.add_argument("--verify-checkpoint-bytes", action="store_true")
    args = ap.parse_args()
    print(json.dumps(analyze(args.output, args.phase, verify_bytes=args.verify_checkpoint_bytes),
                     allow_nan=False, indent=2))
