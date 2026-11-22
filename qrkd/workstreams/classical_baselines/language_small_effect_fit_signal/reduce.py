"""Reduce the sealed W2 P8 treatment's native fit traces using Python stdlib only."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import time

PROTOCOL = "43407ad0d905a6d1b2ddf94600a7ff99a88d9d71"
EXECUTION = "W2-SMALL-R1-P8"
ARM = "row_l2_sparse_r1"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
ROSTER_SHA = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
WITNESS_SHA = "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
LOCK_SHA = "1ac2946a8ec3ba43d9058ea12b4336663e435e4449eaabe36c3d5ecfd56f8610"
SOURCE = {
    "contract.py": "96f5ad40cd1740deb31ea66de951022c4ced24ebad568291f8665c756b29382a",
    "fit.py": "06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
    "run_pilot.py": "782ef55b079e773400dc44ddbe5d6ccb30907a54d7b323ce5936f7486cf018bc",
}
WINDOWS = (("all", 1, 127), ("first", 1, 42), ("middle", 43, 85), ("last", 86, 127))
DOSE, OWNED, OCCURRENCES, SEEDS = 127, 32976, 507, 8
WEIGHT = .025
TERMINAL_FIT_KEYS = (
    "arm", "seed", "scientific_updates", "owned_training_targets", "relation_occurrences",
    "physical_attempts", "physical_training_target_presentations", "verified_amp_skips",
    "initialization_sha256", "teacher_sha256", "fit_attempts_sha256",
)


def need(condition, context):
    if not condition:
        raise ValueError(context)


def digest(blob):
    return sha256(blob).hexdigest()


def scientific_digest(value):
    return digest(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                             sort_keys=True, allow_nan=False).encode("utf8"))


def checked_read(path, expected):
    raw = path.read_bytes()
    need(digest(raw) == expected, f"Input digest mismatch for {path.name}")
    return json.loads(raw)


def is_sha(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def scalar(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Update:
    step: int
    owned: int
    base: float
    huber: float | None
    occupied: int
    distinct: int

    @property
    def weighted(self):
        return WEIGHT * (self.huber if self.huber is not None else 0.)


def metrics(values):
    return {"min": min(values), "median": median(values), "max": max(values)} if values else None


def statistics(updates):
    out = {}
    for label, first, last in WINDOWS:
        selected = [r for r in updates if first <= r.step <= last]
        raw = [r.huber for r in selected if r.huber is not None]
        nonzero = [r for r in selected if r.huber is not None and r.huber > 0]
        out[label] = {
            "applied_steps": len(selected),
            "owned_training_targets": sum(r.owned for r in selected),
            "empty_graph_steps": len(selected) - len(raw),
            "nonempty_zero_huber_steps": len(raw) - len(nonzero),
            "positive_huber_steps": len(nonzero),
            "ordered_pair_occurrences": sum(r.occupied for r in selected),
            "sum_per_step_distinct_undirected_pairs": sum(r.distinct for r in selected),
            "ordered_occurrences_on_positive_huber_steps": sum(r.occupied for r in nonzero),
            "base_ce_plus_kd_per_owned_target": metrics([r.base for r in selected]),
            "raw_mean_huber_nonempty_graphs": metrics(raw),
            "weighted_auxiliary_objective_contribution": metrics([r.weighted for r in selected]),
            "weighted_auxiliary_divided_by_base": metrics([r.weighted / r.base for r in selected]),
        }
    return out


def relation_stats(row, expected, context):
    observed = row["values"]
    graph = observed["relation"]
    need(isinstance(graph, dict), "Missing native relation receipt / " + context)
    plan = {name: graph[name] for name in ("keys", "pairs", "triples")}
    pairs = plan["pairs"]
    need(len(pairs) == row["pair_occurrences"] == expected["pair_occurrences"] and
         scientific_digest(plan) == expected["relation_sha256"], "Ordered graph mismatch / " + context)
    losses = graph["raw_losses"]
    need(set(losses) == ({"relation"} if pairs else set()), "Raw loss graph mismatch / " + context)
    huber = losses.get("relation")
    need(huber is None or (scalar(huber) and huber >= 0), "Invalid Huber / " + context)
    # A present raw key requires a numeric value. Null never represents a valid Huber.
    need(not pairs or huber is not None, "Missing measured Huber / " + context)
    numeric = [observed[k] for k in ("task_ce_sum", "kd_sum", "objective")]
    need(all(scalar(x) for x in numeric), "Nonfinite objective value / " + context)
    base = (.5 * numeric[0] + .5 * numeric[1]) / expected["owned_targets"]
    update = Update(expected["step"], expected["owned_targets"], base, huber, len(pairs), len({tuple(sorted(p)) for p in pairs}))
    residual = abs(base + update.weighted - numeric[2])
    need(scalar(base) and base > 0 and residual <= 3e-6, "Objective identity mismatch / " + context)
    return update, residual


def amp_stats(row, step, previous_after, context):
    values = row["values"]
    obs = row["observation"]
    before, after = obs["amp_before"], obs["amp_after"]
    start_scale, end_scale = before["scale"], after["scale"]
    infs = obs["amp_found_inf"]
    need((previous_after is None or previous_after == before) and scalar(start_scale) and
         scalar(end_scale) and start_scale > 0 and end_scale > 0 and
         start_scale == values["scale_before"] and end_scale == values["scale_after"] and
         bool(infs) and all(isinstance(device, str) and scalar(v) and v >= 0 for device, v in infs) and
         obs["adam_step_before"] == step - 1, "Native AMP antecedent mismatch / " + context)
    if obs["outcome"] == "applied":
        need(values["optimizer_applied"] is True and obs["optimizer_step_calls"] == 1 and
             obs["adam_step_after"] == step and end_scale >= start_scale and all(v == 0 for _, v in infs)
             and obs["retry_rng_hashes"] is None, "Unverified optimizer application / " + context)
        return True, after
    rng = obs["retry_rng_hashes"]
    need(obs["outcome"] == "amp_skip" and values["optimizer_applied"] is False and
         obs["optimizer_step_calls"] == 0 and obs["adam_step_after"] == step - 1 and
         any(v > 0 for _, v in infs) and end_scale == start_scale * before["backoff_factor"] < start_scale and
         isinstance(rng, dict) and set(rng) == {"cpu", "cuda"} and all(is_sha(s) for s in rng.values()),
         "Unverified AMP skip / " + context)
    return False, after


def read_seed(directory, seal, witness, first_charge):
    raw = (directory / "fit-attempts.jsonl").read_bytes()
    trace_sha = digest(raw)
    need(trace_sha == seal["fit_attempts_sha256"], "Fitting trace differs from original terminal seal")
    receipt_raw = (directory / "fit-receipt.json").read_bytes()
    receipt = json.loads(receipt_raw)
    need(all(receipt[k] == seal[k] for k in TERMINAL_FIT_KEYS) and
         receipt["fit_tape_sha256"] == TAPE and receipt["ownership_sha256"] == OWNERS and
         receipt["coefficient"] == WEIGHT, "Fitting-only receipt disagrees with the native terminal seal")
    updates, retries = [], []
    physical_targets, applied_targets = 0, 0
    previous_after = None
    max_residual = 0.
    for i, line in enumerate(raw.splitlines(), start=1):
        row = json.loads(line)
        step = len(updates) + 1
        context = f"seed {seal['seed']} step {step} attempt {i}"
        need(step <= DOSE and row["logical_step"] == step and row["arm_attempt"] == i and
             row["charged_attempt"] == first_charge + i - 1, "Applied/precharge cursor mismatch / " + context)
        expected = witness[step - 1]
        owned = expected["owned_targets"]
        need(owned == row["owned_targets"] == row["values"]["valid_targets"] and
             row["batch_sha256"] == expected["batch_sha256"] and
             row["reference_relation_sha256"] == expected["relation_sha256"],
             "Shared causal fitting tape mismatch / " + context)
        update, residual = relation_stats(row, expected, context)
        max_residual = max(max_residual, residual)
        apply, previous_after = amp_stats(row, step, previous_after, context)
        physical_targets += owned
        if apply:
            updates.append(update)
            applied_targets += owned
        else:
            retries.append({"logical_step": step, "charged_attempt": row["charged_attempt"]})
    need(len(retries) == seal["verified_amp_skips"] and len(retries) < 4 and
         len(updates) + len(retries) == seal["physical_attempts"] and
         physical_targets == seal["physical_training_target_presentations"] and
         len(updates) == seal["scientific_updates"] == DOSE and
         applied_targets == seal["owned_training_targets"] == OWNED and
         sum(u.occupied for u in updates) == seal["relation_occurrences"] == OCCURRENCES,
         "Treatment did not deliver the complete registered scientific dose")
    return updates, {
        "seed": seal["seed"],
        "initialization_sha256": seal["initialization_sha256"],
        "fit_receipt_sha256": digest(receipt_raw),
        "fit_attempts_sha256": trace_sha,
        "fit_attempts_bytes": len(raw),
        "applied_targets": applied_targets,
        "precharged_attempts": seal["physical_attempts"],
        "physical_target_presentations": physical_targets,
        "verified_amp_skips": retries,
        "max_native_objective_reconstruction_abs": max_residual,
        "windows": statistics(updates),
    }


def reduce(escrow_root, roster_path, lock_path, terminal_sha):
    lock = checked_read(lock_path, LOCK_SHA)
    need(lock["pilot_n"] == SEEDS and lock["fixed_before_outcome_unblinding"] and
         lock["fixed_fit_tape_sha256"] == TAPE and lock["roster_sha256"] == ROSTER_SHA,
         "The prospective P8 count lock differs")
    roster = checked_read(roster_path, ROSTER_SHA)
    order = [(r["master_seed"], arm) for r in roster["pilot"] for arm in r["arm_order"]]
    need(roster["study_id"] == EXECUTION and roster["fixed_tape_sha256"] == TAPE and
         len(order) == SEEDS * 2, "Unexpected registered pilot roster")
    native = checked_read(escrow_root / "public-status.json", terminal_sha)
    need(native["execution_id"] == EXECUTION and native["status"] == "complete" and
         native["source_sha256"] == SOURCE and native["pairs_completed"] == SEEDS and
         native["arms_completed"] == SEEDS * 2 and native["development_values_released"] is False,
         "Expected original complete native P8 score-free public status")
    seals = native["sealed_arms"]
    need([(s["seed"], s["arm"]) for s in seals] == order, "Native pilot arm order or seed identity differs")
    expected_rows = checked_read(escrow_root / "fit-witness.json", WITNESS_SHA)
    witness = expected_rows["steps"]
    need(expected_rows["native_tape_sha256"] == TAPE and
         [r["step"] for r in witness] == list(range(1, DOSE + 1)) and
         sum(r["owned_targets"] for r in witness) == OWNED and
         sum(r["pair_occurrences"] for r in witness) == OCCURRENCES, "Training witness dose differs")
    all_updates, per_seed = [], []
    first_charge = 1
    for seal in seals:
        if seal["arm"] == ARM:
            directory = escrow_root / "escrow" / f"seed-{seal['seed']}" / ARM
            rows, receipt = read_seed(directory, seal, witness, first_charge)
            all_updates.extend(rows)
            per_seed.append(receipt)
        first_charge += seal["physical_attempts"]
    init = [r["initialization_sha256"] for r in per_seed]
    need(len(init) == len(set(init)) == SEEDS and all(is_sha(s) for s in init) and
         len(all_updates) == DOSE * SEEDS and first_charge - 1 == native["physical_attempts_precharged"],
         "Pilot initialization, count or physical attempt total differs")
    return {
        "study": EXECUTION + "-FIT",
        "protocol": PROTOCOL,
        "scope": "row-L2 treatment native pre-update fitting objective, no development comparisons",
        "input": {
            "score_free_native_status_sha256": terminal_sha,
            "count_lock_sha256": LOCK_SHA,
            "roster_sha256": ROSTER_SHA,
            "fit_witness_sha256": WITNESS_SHA,
            "fit_tape_sha256": TAPE,
            "native_code_sha256": SOURCE,
            "reducer_sha256": digest(Path(__file__).read_bytes()),
        },
        "windows_inclusive_applied_steps": {label: [first, last] for label, first, last in WINDOWS},
        "relation_coefficient": WEIGHT,
        "base_temperature": 2.,
        "base_output_kd_weight": .5,
        "full_parameter_gradient_norm_recorded": False,
        "full_parameter_update_norm_recorded": False,
        "total": {
            "applied_owned_training_targets": sum(r["applied_targets"] for r in per_seed),
            "precharged_training_attempts": sum(r["precharged_attempts"] for r in per_seed),
            "physical_training_target_presentations": sum(r["physical_target_presentations"] for r in per_seed),
            "verified_amp_skips": sum(len(r["verified_amp_skips"]) for r in per_seed),
            "applied_step_weighted_windows": statistics(all_updates),
        },
        "per_seed": per_seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--count-lock", type=Path, required=True)
    parser.add_argument("--expected-status-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    need(is_sha(args.expected_status_sha256), "Pass the independently authenticated original status digest")
    wall, cpu = time.perf_counter(), time.process_time()
    out = reduce(args.pilot_root, args.roster, args.count_lock, args.expected_status_sha256)
    out["reducer_cost"] = {"wall_s": time.perf_counter() - wall, "process_cpu_s": time.process_time() - cpu}
    with args.output.open("x", encoding="utf8", newline="\n") as handle:
        handle.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Complete fitting-only P8 aggregate written.")


if __name__ == "__main__":
    main()
