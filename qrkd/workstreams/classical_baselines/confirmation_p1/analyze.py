"""Audit actual paired dose and owned metric denominators before P1 inference."""

import argparse
import json
import math
from pathlib import Path
import statistics

from eligibility import (CRITICAL, DESIGN, PAIR_FIELDS, QUESTIONS, REGISTRY, SEEDS, Invalid,
                         budget_of, check_contrast, compare, design_gate, digest, keyed, metric_of,
                         namespace_of, release_check, require, sha)


def whole(value, field, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid integer {field}")
    return value


def number(value, field, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"Invalid numeric {field}")
    return value


def verify_scope(ledger, contrast, split):
    require(ledger["namespace"] == namespace_of(contrast) and ledger["split"] == split,
            "Score ledger split/domain mismatch")
    sha(ledger["source_sha256"], "source revision")
    sha(ledger["ledger_sha256"], "absolute split/row ledger")
    require(ledger["metric"] == metric_of(contrast), "Score metric differs from registered domain")


def owner_roster(ledger):
    metric = ledger["metric"]
    items = ledger["rows"] if metric == "vision" else ledger["documents"]
    require(items, "Empty evaluation roster")
    rows = keyed(items, "id")
    require(all(((isinstance(key, str) and key) or (type(key) is int and key >= 0)) for key in rows), "Missing evaluation primary ID")
    for row in items:
        sha(row["group"], "source component")
    if metric == "vision":
        owners = list(rows)
    else:
        owners = []
        for row in items:
            first, end = row["owned_range"]
            whole(first, "first owned offset", 1)
            whole(end, "exclusive last offset", first + 1)
            owners.extend([row["id"], offset] for offset in range(first, end))
    require(sha(ledger["owner_sha256"], "owner roster") == digest(owners), "Owner roster digest mismatch")
    return owners, rows


def aggregate(ledger, receipt):
    """Exact ordered owners are part of the evidence, including repeated physical rows."""
    owners, rows = owner_roster(ledger)
    require(receipt["ledger_sha256"] == ledger["ledger_sha256"], "Receipt uses another ledger")
    require(receipt["owner_sha256"] == ledger["owner_sha256"], "Missing, duplicated or reordered owner")
    total_count = whole(receipt["count"], "evaluation count", 1)
    require(total_count == len(owners), "Owner denominator mismatch")
    metric = ledger["metric"]
    if metric == "vision":
        if "ids" in receipt:
            require(receipt["ids"] == owners, "Evaluated image identity/order differs from roster")
        num = whole(receipt["correct"], "correct images")
        require(num <= total_count, "More correct predictions than rows")
        return {"score": num / total_count, "correct": num, "count": total_count,
                "distinct_groups": len({row["group"] for row in rows.values()})}
    documents = keyed(receipt["documents"], "id")
    require(list(documents) == list(rows), "Document IDs or order differ from ledger")
    totals = []
    for identity, row in rows.items():
        first, end = row["owned_range"]
        source = documents[identity]
        require(whole(source["count"], "document target count", 1) == end - first,
                "Document owned offset count differs from ledger")
        totals.append(number(source["nll_sum"], "document NLL sum"))
    nll = math.fsum(totals)
    mean = nll / total_count
    try:
        ppl = math.exp(mean)
    except OverflowError:
        ppl = None
    return {"score": mean, "nll_sum": nll, "count": total_count, "perplexity": ppl,
            "distinct_groups": len({row["group"] for row in rows.values()}), "documents": len(rows)}


def train_dose(metric, budget, plan, arm, transfer_horizon=None):
    expected = DESIGN["training_dose"][metric]
    for key in (("batch", "optimizer", "lr") if metric == "vision" else
                ("batch_rows", "context", "stride", "optimizer", "lr", "weight_decay")):
        require(plan[key] == expected[key], f"Wrong {metric} {key}")
    if metric == "language":
        require(plan["exact_vocabulary"] is True, "Language head does not use exact vocabulary logits")
    units = plan["units_per_update"]
    require(units, "Empty update tape")
    if metric == "vision":
        require(all(type(n) is int and n == expected["batch"] for n in units), "Vision batch size changed")
    else:
        maximum = expected["batch_rows"] * (expected["context"] - 1)
        require(all(type(n) is int and 0 < n <= maximum for n in units), "Out-of-range owned tokens/update")
    steps = whole(arm["updates"], "applied updates", 1)
    require(steps <= len(units), "Applied update absent from tape")
    total = sum(units[:steps])
    require(whole(arm["units"], "processed examples/tokens", 1) == total, "Training dose denominator differs from tape")
    transfer_kind = transfer_horizon["kind"] if transfer_horizon is not None else None
    if transfer_horizon is not None:
        require(transfer_kind in {"fixed_updates", "owned_token_floor", "active_ceiling"},
                "Undefined prospectively locked transfer horizon")
        if transfer_kind == "fixed_updates":
            require(steps == whole(transfer_horizon["updates"], "transfer update horizon", 1),
                    "Run stopping dose differs from transfer update horizon")
        elif transfer_kind == "owned_token_floor":
            require(metric == "language", "Owned-token transfer horizon on vision")
            floor = whole(transfer_horizon["tokens"], "transfer token horizon", 1)
            require(total - units[steps - 1] < floor <= total,
                    "Run stopping dose differs from first complete transfer token crossing")
        if transfer_kind != "active_ceiling":
            return None
    if budget == "trial" and transfer_kind != "active_ceiling":
        if metric == "vision":
            require(steps == expected["steps"], "Incomplete fixed vision dose")
        else:
            floor = expected["owned_train_tokens_floor"]
            require(total - units[steps - 1] < floor <= total,
                    "Fixed language dose did not stop on first complete crossing")
    else:
        timing = arm["timing"]
        if transfer_kind == "active_ceiling":
            cap = number(transfer_horizon["ceiling_s"], "transfer training ceiling", 1e-12)
        else:
            cap = DESIGN["trial_policy"]["portfolio"]["final_compute_ceiling_s_per_seed"][metric]
        require(timing["ceiling_s"] == cap, "Wrong per-seed compute ceiling")
        checkpoint = number(timing["checkpoint_s"], "last eligible completed checkpoint", 1e-12)
        spent = number(timing["train_active_s"], "active training")
        require(checkpoint <= cap <= spent, "Compute checkpoint or spend violates ceiling")
        next_checkpoint = timing["first_over_cap_s"]
        if next_checkpoint is None:
            require(checkpoint == cap, "Compute run lacks first over-cap update evidence")
        else:
            require(cap < number(next_checkpoint, "first over-cap completed update") <= spent,
                    "Compute run lacks first over-cap update evidence")
        n_over = 1 if next_checkpoint is not None else 0
        require(whole(timing["attempted_updates"], "attempted updates", 1) == steps + n_over,
                "Selected checkpoint is not the latest at/below the ceiling")
        require(steps + n_over <= len(units), "Clock crossed on update absent from tape")
        return {"device": timing["device"], "clock": timing["clock"], "active_s": spent,
                "checkpoint_s": checkpoint, "residual_s": cap - checkpoint, "overrun_s": spent - cap,
                "final_scoring_s": number(timing["scoring_s"], "final evaluation overhead")}
    return None


def matched_compute(metric, rows, development):
    budget = DESIGN["trial_policy"]["compute"]["method_group_search_ceiling_s"][metric]
    limit = 1 + DESIGN["trial_policy"]["portfolio"]["realized_cost_match_relative_max"]
    cold = {}
    domains = set()
    for side in ("candidate", "reference"):
        item = development[side]
        sha(item["ledger_sha256"], "full development expense ledger")
        require(item["ceiling_s"] == budget, "Wrong aggregate development search ceiling")
        cold[side] = number(item["cold_active_s"], "development cold active spend", 1e-12)
        require(cold[side] <= budget + number(item["overrun_s"], "charged development overrun"),
                "Unaccounted development compute beyond cap")
        domains.add((item["device"], item["clock"]))
    ratios = {}
    require(len(rows) == len(SEEDS), "Incomplete realized compute pairing")
    for row in rows:
        a = row["candidate"]["timing"]
        b = row["reference"]["timing"]
        domains.update(((a["device"], a["clock"]), (b["device"], b["clock"])))
        costs = (a["active_s"], b["active_s"])
        ratios[row["seed"]] = max(costs) / min(costs)
    require(len(domains) == 1 and all(domains.pop()), "Different hardware/resource clock in compute comparison")
    aggregate_ratio = max(cold.values()) / min(cold.values())
    matched = aggregate_ratio <= limit and all(ratio <= limit for ratio in ratios.values())
    return {"label": "matched_realized_cost" if matched else "same_ceiling_only",
            "development_cold_s": cold, "development_ratio": aggregate_ratio, "seed_ratios": ratios,
            "maximum_ratio": limit}


def analyze_pair(pair, contrast, lock, ledger):
    metric, budget = metric_of(contrast), budget_of(contrast)
    seed = pair["seed"]
    if pair["candidate"]["status"] != "complete" or pair["reference"]["status"] != "complete":
        return {"seed": seed, "status": "incomplete", "arm_statuses": {
            side: pair[side]["status"] for side in ("candidate", "reference")}}
    plan = pair["plan"]
    planned_digest = sha(pair["plan_sha256"], "paired plan")
    require(planned_digest == digest(plan), "Paired plan digest mismatch")
    require(str(seed) in lock["seed_plan_sha256"] and lock["seed_plan_sha256"][str(seed)] == planned_digest,
            "Run plan differs from contrast seed lock")
    horizon = None
    if REGISTRY[contrast] == "C05":
        horizon = plan["transfer_horizon"]
        require(lock["horizon_sha256"] == digest(horizon), "Changed transfer horizon")
    record = {"seed": seed, "status": "complete"}
    for side in ("candidate", "reference"):
        arm = pair[side]
        require(type(arm["seed"]) is int and arm["seed"] == seed, "Arm assigned to another paired seed")
        require(arm["selection_sha256"] == lock[side]["selection_sha256"], "Arm is outside the locked selection")
        require(arm["recipe_or_checkpoints_sha256"] == lock[side]["recipe_or_checkpoints_sha256"],
                "Arm recipe/checkpoint lock mismatch")
        sha(arm["receipt_sha256"], "raw run receipt")
        sha(arm["checkpoint_sha256"], "evaluated checkpoint")
        require(arm["plan_sha256"] == planned_digest, "Arm changed schedule/dose plan")
        actual_context = arm["pair_context"]
        for key in PAIR_FIELDS:
            if key == "tuple_tape" and contrast.endswith("_pairs"):
                expected = plan["tuple_tape_replacement"] if side == "reference" else plan[key]
            else:
                expected = plan[key]
            require(sha(expected, key) == actual_context[key], f"Unpaired {key}")
        timing = train_dose(metric, budget, plan, arm, horizon)
        record[side] = {**aggregate(ledger, arm["evaluation"]), "timing": timing,
                        "receipt_sha256": arm["receipt_sha256"], "checkpoint_sha256": arm["checkpoint_sha256"],
                        "updates": arm["updates"], "train_units": arm["units"]}
    require(pair["candidate"]["receipt_sha256"] != pair["reference"]["receipt_sha256"],
            "Single run receipt assigned to both methods")
    if horizon and horizon["kind"] == "active_ceiling":
        candidate = record["candidate"]["timing"]
        reference = record["reference"]["timing"]
        require(all(candidate[key] == reference[key] and candidate[key] for key in ("device", "clock")),
                "Transfer budget compares different devices or clocks")
    a, b = record["candidate"]["score"], record["reference"]["score"]
    record["benefit"] = a - b if metric == "vision" else b - a
    return record


def solve_contrast(contrast, item, scope, all_locks):
    question = REGISTRY[contrast]
    metric = metric_of(contrast)
    split = "development" if scope == "development" else "synthetic"
    ledger, lock = item["ledger"], item["lock"]
    require(lock["contrast"] == contrast, "Arm lock points at another contrast")
    verify_scope(ledger, contrast, split)
    check_contrast(lock, all_locks)
    for field in ("source_sha256", "ledger_sha256", "owner_sha256"):
        require(lock[field] == ledger[field], "Evaluation is outside the locked owner roster")
    require(lock["paired_plan_sha256"] == digest(lock["seed_plan_sha256"]), "Seed plan collection digest mismatch")
    roster = DESIGN["development_seeds"] if scope == "development" else SEEDS
    rows = keyed(item["pairs"], "seed")
    require(all(type(seed) is int and seed in roster for seed in rows), "Unexpected paired training seed")
    require(set(lock["seed_plan_sha256"]) == {str(seed) for seed in roster}, "Seed plan roster differs from design")
    pairs = []
    for seed in roster:
        if seed not in rows:
            pairs.append({"seed": seed, "status": "missing"})
        else:
            try:
                pairs.append(analyze_pair(rows[seed], contrast, lock, ledger))
            except (Invalid, KeyError, TypeError, ValueError, OverflowError) as error:
                pairs.append({"seed": seed, "status": "ineligible", "reason": str(error)})
    valid = [row for row in pairs if row["status"] == "complete"]
    family = len(QUESTIONS[question])
    delta = DESIGN["endpoints"]["thresholds"][metric]
    result = {"question": question, "metric": metric, "budget": budget_of(contrast), "family_size": family,
              "margin": delta, "complete_pairs": len(valid), "pairs": pairs, "interval": None,
              "sd_limit_for_halfwidth_at_margin": delta * math.sqrt(len(SEEDS)) / CRITICAL[family],
              "status": "development_only" if scope == "development" else "incomplete"}
    if valid:
        effects = [row["benefit"] for row in valid]
        result["descriptive"] = {"mean": statistics.mean(effects),
                                 "sd": statistics.stdev(effects) if len(effects) > 1 else None,
                                 "minimum": min(effects), "maximum": max(effects),
                                 "median": statistics.median(effects),
                                 "positive": sum(effect > 0 for effect in effects),
                                 "negative": sum(effect < 0 for effect in effects),
                                 "zero": sum(effect == 0 for effect in effects)}
    if len(valid) != len(roster) or scope == "development":
        return result
    if budget_of(contrast) == "compute":
        try:
            result["compute"] = matched_compute(metric, valid, item["development_cost"])
        except (Invalid, KeyError, TypeError, ValueError) as error:
            return {**result, "status": "compute_ineligible", "compute_reason": str(error)}
    a = {row["seed"]: row["candidate"]["score"] for row in valid}
    b = {row["seed"]: row["reference"]["score"] for row in valid}
    try:
        interval = compare(question, contrast, metric, a, b)
    except ValueError as error:
        return {**result, "status": "undefined_precision", "interval_error": str(error)}
    return {**result, "status": "synthetic_complete", "interval": interval,
            "zero_variance": interval["sd"] == 0,
            "halfwidth_at_most_margin": interval["halfwidth"] <= delta}


def analyze(packet):
    design_gate(packet)
    scope = packet["scope"]
    require(scope in {"synthetic", "development"}, "This preparation accepts no real protected score packet")
    contrasts = keyed(packet["contrasts"], "contrast")
    require(set(contrasts) <= REGISTRY.keys(), "Unregistered contrast in analysis packet")
    locks = {key: value["lock"] for key, value in contrasts.items()}
    results = {}
    for contrast in REGISTRY:
        if contrast not in contrasts:
            results[contrast] = {"status": "missing", "family_size": len(QUESTIONS[REGISTRY[contrast]])}
        else:
            try:
                results[contrast] = solve_contrast(contrast, contrasts[contrast], scope, locks)
            except (Invalid, KeyError, TypeError, ValueError, OverflowError) as error:
                results[contrast] = {"status": "ineligible", "reason": str(error),
                                     "family_size": len(QUESTIONS[REGISTRY[contrast]])}
    return {"scope": scope, "conditional_on_evaluation_examples": True, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("analyze", "readiness"))
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    try:
        packet = json.loads(args.packet.read_bytes())
        result = release_check(packet) if args.mode == "readiness" else analyze(packet)
    except (Invalid, KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        parser.exit(2, f"Ineligible packet: {error}\n")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
