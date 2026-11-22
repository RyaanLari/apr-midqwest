"""Reproducible P1 fixtures using synthetic, archived fit/dev and ownership-only inputs."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from analyze import analyze, owner_roster
from eligibility import (CONTROLS, CORE, DESIGN, DESIGN_SHA, GEOMETRY, PAIR_FIELDS, QUESTIONS, REGISTRY, SELECTION_AUTHORITIES,
                         SEEDS, SOURCES, TASKS, Invalid, budget_of, digest, metric_of, namespace_of,
                         release_check)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stamp(label):
    return digest(["synthetic P1 fixture", label])


def envelope(scope):
    return {"protocol": "PROTO-001-P1-A1", "design_sha256": DESIGN_SHA, "scope": scope}


def arm_selection(family, slot):
    policy = DESIGN["trial_policy"]
    if family == "ordinary_kd":
        return {"family": family, "slot": slot, "kd": policy["kd_configs"][slot],
                "target": "none", "geometry": None}
    relation = policy["relation_configs"][slot]
    geometry = {key: stamp(key) for key in ("tap", "pooling", "normalization", "tuples")}
    geometry.update({"weight": relation["lambda"], "input_scale": relation["scale"]})
    return {"family": family, "slot": slot, "kd": {"T": 2, "kd": 0.5},
            "target": "true_teacher", "geometry": geometry}


def lock_arm(selection):
    return {"selection": deepcopy(selection), "selection_sha256": digest(selection),
            "recipe_or_checkpoints_sha256": stamp(["recipe", selection])}


def selections(contrast):
    question = REGISTRY[contrast]
    a = arm_selection("dense_fidelity_r1", 0)
    if question in {"C01", "C05"}:
        return a, arm_selection("ordinary_kd", 3)
    if question == "C02":
        return arm_selection("first_wire_hs_r1", 2), arm_selection("trig_r1", 0)
    b = deepcopy(a)
    tail = contrast.split("_", 1)[1]
    if question == "C03":
        b["target"] = CONTROLS[tail]
    else:
        factor = GEOMETRY[tail]
        b["geometry"][factor] = 0.1 if factor == "weight" else stamp(["changed", factor])
    return a, b


def identity(contrast, split):
    domain = namespace_of(contrast)
    lane = "transfer" if REGISTRY[contrast] == "C05" else "core"
    ledger = {"metric": metric_of(contrast), "namespace": domain, "split": split,
              "source_sha256": stamp(["source", domain]), "ledger_sha256": stamp(["ledger", lane, domain])}
    if ledger["metric"] == "vision":
        # Deliberate physical duplicates in one source component still have distinct score keys.
        rows = [{"id": str(i), "group": stamp([domain, lane, i // 2])} for i in range(100)]
        owners = [row["id"] for row in rows]
        ledger["rows"] = rows
    else:
        rows = [{"id": f"{domain}:{lane}:{i}", "group": stamp([domain, lane, i]), "owned_range": [1, count+1]}
                for i, count in enumerate((2, 8))]
        owners = [[row["id"], i] for row in rows for i in range(*row["owned_range"])]
        ledger["documents"] = rows
    return {**ledger, "owner_sha256": digest(owners)}


def example_plan(contrast, seed):
    metric, budget = metric_of(contrast), budget_of(contrast)
    allowed = DESIGN["training_dose"][metric]
    plan = {key: stamp([key, seed]) for key in PAIR_FIELDS}
    plan.update(allowed)
    if contrast.endswith("_pairs"):
        plan["tuple_tape_replacement"] = stamp(["tuple replacement", seed])
    units, count = (16, 128) if metric == "vision" else (256, 128)
    plan["units_per_update"] = [units] * (count if budget == "trial" else 200)
    plan["exact_vocabulary"] = True
    if REGISTRY[contrast] == "C05":
        plan["transfer_horizon"] = {"kind": "fixed_updates", "updates": 128}
    return plan


def lock_contrast(contrast, ledger, plans):
    a, b = selections(contrast)
    lane = "transfer" if REGISTRY[contrast] == "C05" else "core"
    lock = {"contrast": contrast, "candidate": lock_arm(a), "reference": lock_arm(b),
            "namespace": namespace_of(contrast), "lane": lane, "seeds": SEEDS,
            "analysis_sha256": stamp("analysis"),
            "locked_utc": "2026-11-22T00:05:00Z", "lock_record_sha256": stamp(["lock", contrast]),
            "seed_plan_sha256": {str(seed): digest(plan) for seed, plan in plans.items()}}
    for field in ("source_sha256", "owner_sha256", "ledger_sha256"):
        lock[field] = ledger[field]
    lock["paired_plan_sha256"] = digest(lock["seed_plan_sha256"])
    if REGISTRY[contrast] == "C05":
        lock.update({"inherited_from": f"{SOURCES[contrast]}_kd_trial", "target_architecture": contrast,
                     "shape_adapter_sha256": stamp(["shape", contrast]), "horizon_sha256": digest(next(iter(plans.values()))["transfer_horizon"]),
                     "overlap_audit_sha256": stamp(["overlaps", contrast]), "retuned": False})
    return lock


def simulated_arm(side, seed, index, contrast, ledger, lock, plan):
    metric, budget = metric_of(contrast), budget_of(contrast)
    nums = {"ledger_sha256": ledger["ledger_sha256"], "owner_sha256": ledger["owner_sha256"]}
    if metric == "vision":
        nums.update({"count": 100, "correct": 51 if side == "candidate" else 50})
        if contrast == "mnist_portfolio_trial" and side == "candidate":
            nums["correct"] = 50 + index
    else:
        n1 = 4 if side == "candidate" else 4.2
        nums.update({"count": 10, "documents": [
            {"id": ledger["documents"][0]["id"], "count": 2, "nll_sum": n1},
            {"id": ledger["documents"][1]["id"], "count": 8, "nll_sum": 40},
        ]})
    steps = 128 if budget == "trial" else 138 if side == "candidate" else 115
    run = {**lock[side], "seed": seed, "status": "complete", "plan_sha256": digest(plan),
           "receipt_sha256": stamp([contrast, seed, side, "receipt"]),
           "checkpoint_sha256": stamp([contrast, seed, side, "checkpoint"]),
           "pair_context": {key: plan[key] for key in PAIR_FIELDS},
           "evaluation": nums, "updates": steps, "units": sum(plan["units_per_update"][:steps])}
    if contrast.endswith("_pairs") and side == "reference":
        run["pair_context"]["tuple_tape"] = plan["tuple_tape_replacement"]
    if budget == "compute":
        cap = DESIGN["trial_policy"]["portfolio"]["final_compute_ceiling_s_per_seed"][metric]
        run["timing"] = {"device": "synthetic_cpu", "clock": "monotonic wall",
                         "ceiling_s": cap, "checkpoint_s": cap-1, "train_active_s": cap+0.5,
                         "first_over_cap_s": cap+0.25, "attempted_updates": steps+1, "scoring_s": 2}
    return run


def synthetic():
    packet = {**envelope("synthetic"), "contrasts": []}
    lane_ledger = {"core": {}, "transfer": {}}
    for contrast in REGISTRY:
        ledger = identity(contrast, "synthetic")
        plans = {seed: example_plan(contrast, seed) for seed in SEEDS}
        lock = lock_contrast(contrast, ledger, plans)
        pairs = [
            {"seed": seed, "plan": plan, "plan_sha256": digest(plan), **{
                side: simulated_arm(side, seed, i, contrast, ledger, lock, plan)
                for side in ("candidate", "reference")}}
            for i, (seed, plan) in enumerate(plans.items())
        ]
        row = {"contrast": contrast, "ledger": ledger, "lock": lock, "pairs": pairs}
        if budget_of(contrast) == "compute":
            domain = metric_of(contrast)
            cap = DESIGN["trial_policy"]["compute"]["method_group_search_ceiling_s"][domain]
            row["development_cost"] = {side: {
                "ledger_sha256": stamp([contrast, side, "budget"]), "ceiling_s": cap,
                "cold_active_s": 100 if side == "candidate" else 120 if contrast == "mnist_kd_compute" else 102,
                "overrun_s": 0, "device": "synthetic_cpu", "clock": "monotonic wall",
            } for side in ("candidate", "reference")}
        packet["contrasts"].append(row)
        lane = lock["lane"]
        lane_ledger[lane][lock["namespace"]] = {
            **{key: lock[key] for key in ("ledger_sha256", "source_sha256", "owner_sha256")},
            "lane": lane, "custody_sha256": stamp(["custody", lane, lock["namespace"]]),
        }
    dependencies = sorted(set(TASKS["CONF-001"]["depends_on"] + TASKS["TRANSFER-001"]["depends_on"]))
    readiness = {**envelope("synthetic_readiness"), "locks": [row["lock"] for row in packet["contrasts"]],
                 "lane_ledger": lane_ledger, "analysis_frozen_utc": "2026-11-22T00:00:00Z",
                 "analysis_sha256": stamp("analysis"),
                 "first_score_access_utc": {"core": None, "transfer": None},
                 "dependencies": [{"task": dep, "status": "accepted", "record_sha256": stamp(dep),
                                   "released_utc": "2026-11-22T00:01:00Z"} for dep in dependencies]}
    for dep in readiness["dependencies"]:
        dep["reviewed_selections"] = {
            row["contrast"]: {side: row["lock"][side]["selection_sha256"] for side in ("candidate", "reference")}
            for row in packet["contrasts"] if SELECTION_AUTHORITIES.get(REGISTRY[row["contrast"]]) == dep["task"]}
    return packet, readiness


def rejects(function, packet):
    try:
        function(packet)
    except Invalid as error:
        return str(error)
    raise AssertionError("An ineligible packet passed")


def check_synthetic():
    packet, ready = synthetic()
    result = analyze(packet)["results"]
    assert len(result) == 30
    assert all(row["status"] == "synthetic_complete" for row in result.values()), {
        key: row.get("reason", row["status"]) for key, row in result.items() if row["status"] != "synthetic_complete"}
    assert result["mnist_kd_trial"]["interval"]["decision"] == "practical_equivalence"
    assert result["mnist_kd_trial"]["interval"]["decision_bounds"] == [0.01, 0.01]
    assert result["mnist_kd_trial"]["zero_variance"]
    assert result["wikitext2_kd_trial"]["interval"]["decision_bounds"] == [0.02, 0.02]
    assert result["wikitext2_kd_trial"]["pairs"][0]["candidate"]["score"] == 4.4
    varied = result["mnist_portfolio_trial"]["interval"]
    halfwidth = 3.3352949398170852 * math.sqrt(.0006 / 8)
    assert math.isclose(varied["mean"], .035, abs_tol=1e-15)
    assert math.isclose(varied["halfwidth"], halfwidth, abs_tol=1e-15)
    assert varied["decision"] == "unresolved"
    assert result["mnist_kd_compute"]["compute"]["label"] == "same_ceiling_only"
    assert result["wikitext2_kd_compute"]["compute"]["label"] == "matched_realized_cost"
    evaluated = release_check(ready)
    assert all(gate["metadata_complete"] for gate in evaluated["gates"].values())
    assert evaluated["production_score_authorized"] is False
    bad = {}
    for label in ("missing_core", "missing_transfer_parent", "late_lock", "wrong_transfer_recipe",
                  "wrong_factor", "wrong_control", "wrong_reviewed_winner", "reused_transfer_lane", "rogue_contrast"):
        altered = deepcopy(ready)
        locks = {row["contrast"]: row for row in altered["locks"]}
        if label == "missing_core":
            del altered["locks"][CORE.index("mnist_pairs")]
        elif label == "missing_transfer_parent":
            altered["dependencies"] = [r for r in altered["dependencies"] if r["task"] != "CONF-001"]
        elif label == "late_lock":
            altered["first_score_access_utc"]["core"] = "2026-11-22T00:04:00Z"
        elif label == "wrong_transfer_recipe":
            locks["ptb_gpt2_384"]["candidate"] = lock_arm(arm_selection("dense_fidelity_r1", 1))
        elif label == "wrong_factor":
            row = locks["mnist_layer"]
            wrong = deepcopy(row["reference"]["selection"])
            wrong["geometry"]["pooling"] = stamp("wrong_pool")
            row["reference"] = lock_arm(wrong)
        elif label == "wrong_control":
            locks["mnist_permute"]["reference"] = locks["mnist_collapse"]["reference"]
        elif label == "wrong_reviewed_winner":
            locks["mnist_portfolio_trial"]["reference"] = lock_arm(arm_selection("linear", 0))
        elif label == "reused_transfer_lane":
            core = altered["lane_ledger"]["core"]["wikitext2"]
            altered["lane_ledger"]["transfer"]["wikitext2"].update({
                key: core[key] for key in ("ledger_sha256", "owner_sha256")})
            bad[label] = rejects(release_check, altered)
            continue
        else:
            altered["locks"].append({"contrast": "unregistered"})
            bad[label] = rejects(release_check, altered)
            continue
        out = release_check(altered)["gates"]
        target = "TRANSFER-001" if "transfer" in label else "CONF-001"
        assert not out[target]["metadata_complete"], (label, out)
        bad[label] = out[target]
    for label, contrast in (("missing_seed", "mnist_kd_trial"), ("duplicated_seed", "mnist_kd_trial"),
                            ("failed_seed", "mnist_kd_trial"), ("unpaired_init", "mnist_kd_trial"),
                            ("wrong_checkpoint_recipe", "mnist_kd_trial"), ("wrong_examples", "mnist_kd_trial"),
                            ("repeated_owner", "wikitext2_kd_trial"), ("denominator", "wikitext2_kd_trial"),
                            ("wrong_crossing", "wikitext2_kd_trial"), ("mixed_device", "mnist_kd_compute"),
                            ("wrong_cap_checkpoint", "mnist_kd_compute"), ("resolution", "wikitext2_kd_trial"),
                            ("transfer_horizon", "cifar10_compact")):
        altered = deepcopy(packet)
        item = next(row for row in altered["contrasts"] if row["contrast"] == contrast)
        arm = item["pairs"][0]["candidate"]
        evaluation = arm["evaluation"]
        if label == "missing_seed":
            item["pairs"].pop()
        elif label == "duplicated_seed":
            item["pairs"].append(deepcopy(item["pairs"][0]))
        elif label == "failed_seed":
            arm["status"] = "failed"
        elif label == "unpaired_init":
            arm["pair_context"]["initial_state"] = stamp("other init")
        elif label == "wrong_checkpoint_recipe":
            arm["recipe_or_checkpoints_sha256"] = stamp("other recipe")
        elif label == "wrong_examples":
            arm["units"] -= 1
        elif label == "repeated_owner":
            evaluation["documents"][1]["id"] = evaluation["documents"][0]["id"]
        elif label == "denominator":
            evaluation["documents"][1]["count"] -= 1
        elif label == "wrong_crossing":
            arm["updates"] -= 1
            arm["units"] -= 256
        elif label == "mixed_device":
            arm["timing"]["device"] = "different"
        elif label == "transfer_horizon":
            item["lock"]["horizon_sha256"] = stamp("changed transfer horizon")
        elif label == "wrong_cap_checkpoint":
            arm["timing"]["attempted_updates"] += 1
        else:
            for pairs in item["pairs"]:
                for side in ("candidate", "reference"):
                    pairs[side]["evaluation"]["documents"][1]["nll_sum"] = 2e15
        row = analyze(altered)["results"][contrast]
        assert row["status"] in {"incomplete", "ineligible", "compute_ineligible", "undefined_precision"}, label
        assert row.get("interval") is None
        bad[label] = {"status": row["status"], "reason": row.get("reason") or row.get("compute_reason")
                      or row.get("interval_error"), "rejected_pairs": [
                          entry for entry in row.get("pairs", []) if entry["status"] != "complete"]}
    bad["protected_score"] = rejects(analyze, {**packet, "scope": "protected"})
    return {"positive": {key: {"pairs": row["complete_pairs"], "interval": row["interval"],
                               "compute": row.get("compute")} for key, row in result.items()},
            "readiness": evaluated, "negative": bad}


def check_vision(archive):
    trial_path = archive / "complete-trial-audit.json"
    compute_path = archive / "complete-compute-audit.json"
    assert file_sha(trial_path) == "086680e922a808be33e44fa86e81fa9576bbbf7c4b19358960986328c42d1a30"
    assert file_sha(compute_path) == "0d72d1b8355b6ed163743d15ec13e1d94fc27b0dae9ca40c98ad03defc3151d0"
    audit, compute = read(trial_path), read(compute_path)
    inputs = read(archive / "prepared-inputs.json")["inputs"]
    selected = Path(inputs["selected_path"])
    assert file_sha(selected) == inputs["selected_sha256"]
    assert file_sha(Path(inputs["release_path"])) == inputs["release_sha256"]
    ids = read(selected)["dev"]
    counts = inputs["eligible_counts"]["dev"]
    assert len(set(ids)) == len(ids) == counts["physical_rows"] == counts["unique_groups"] == 2048
    assert digest(ids) == inputs["id_hashes"]["dev"] == audit["split_id_hashes"]["dev"]
    ledger = {"metric": "vision", "namespace": "mnist", "split": "development",
              "source_sha256": digest(inputs["source"]), "ledger_sha256": inputs["selected_sha256"],
              "owner_sha256": digest(ids),
              # Signed source audit attests that each selected physical row is its own group.
              "rows": [{"id": identity, "group": digest(["fixture singleton", identity])} for identity in ids]}
    packet = {**envelope("development"), "contrasts": []}
    for question, contrast in (("C01", "mnist_kd_trial"), ("C02", "mnist_portfolio_trial")):
        plans = {}
        pairs = []
        for seed in DESIGN["development_seeds"]:
            arm_data = {}
            a, b = audit["comparisons"][question]["matched_cells"]
            for side, cell in (("candidate", b), ("reference", a)):
                slot = cell["selected_registered_configuration"]
                assert (slot["family"], slot["slot"]) == (selections(contrast)[0 if side == "candidate" else 1]["family"],
                                                          selections(contrast)[0 if side == "candidate" else 1]["slot"])
                family, index = slot["family"], slot["slot"]
                path = archive / "trial" / f"trial__development__{family}__s{index}__{seed}"
                receipt_path = path / "receipt.json"
                receipt = read(receipt_path)
                setup = read(path / "setup.json")
                meta, schedule = setup["setup"], setup["paired_schedule"]
                assert receipt["status"] == "complete" and receipt["steps"] == 128
                assert file_sha(path / "student.latest.pt") == receipt["checkpoint_sha256"]
                assert receipt["teacher_sha256"] == meta["teacher_sha256"] == audit["teacher_sha256"]
                assert receipt["trial"] == meta["trial"] and receipt["input_ids_sha256"] == meta["input_ids_sha256"]
                assert receipt["trial"]["seed"] == seed
                for key, expected in audit["paired_identities"][str(seed)].items():
                    assert meta[key] == expected
                assert schedule["hash"] == meta["schedule_sha256"]
                trace = schedule["steps"]
                assert len(trace) == 128 and all(len(step["ids"]) == 16 for step in trace)
                plan = {**DESIGN["training_dose"]["vision"], "units_per_update": [len(s["ids"]) for s in trace],
                        "initial_state": meta["initialization_sha256"], "schedule": schedule["hash"],
                        "tuple_tape": digest([s["tuples"] for s in trace]), "rng": digest(meta["seeds_epoch_zero"]),
                        "optimizer_recipe": digest(meta["optimizer"]), "inputs": digest(meta["input_ids_sha256"]),
                        "teacher": meta["teacher_sha256"], "student_arch": digest(meta["architecture"]),
                        "preprocessing": digest(inputs["source"]["input_transform"]),
                        "evaluator": receipt["registration_sha256"]}
                assert plans.setdefault(seed, plan) == plan
                dev = receipt["development"]
                assert dev["correct"] == slot["two_seed_correct"][str(seed)]
                assert dev["development_ids_sha256"] == ledger["owner_sha256"] and dev["examples"] == len(ids)
                arm_data[side] = {"seed": seed, "status": receipt["status"], "plan_sha256": digest(plan),
                                  "pair_context": {key: plan[key] for key in PAIR_FIELDS},
                                  "receipt_sha256": file_sha(receipt_path), "checkpoint_sha256": receipt["checkpoint_sha256"],
                                  "updates": receipt["steps"], "units": sum(plan["units_per_update"]),
                                  "evaluation": {"count": dev["examples"], "correct": dev["correct"],
                                                 "ledger_sha256": ledger["ledger_sha256"],
                                                 "owner_sha256": dev["development_ids_sha256"]}}
            pairs.append({"seed": seed, "plan": plan, "plan_sha256": digest(plan), **arm_data})
        lock = lock_contrast(contrast, ledger, plans)
        for pair in pairs:
            for side in ("candidate", "reference"):
                # Historical D1 runs are development fixtures. This is a binding receipt reference,
                # not a retroactive prospective lock.
                pair[side].update(lock[side])
        packet["contrasts"].append({"contrast": contrast, "ledger": ledger, "pairs": pairs, "lock": lock})
    analyzed = analyze(packet)
    result = {}
    for all_rows in analyzed["results"].values():
        assert all_rows.get("interval") is None
    for question, contrast in (("C01", "mnist_kd_trial"), ("C02", "mnist_portfolio_trial")):
        cell = analyzed["results"][contrast]
        assert cell["status"] == "development_only" and cell["complete_pairs"] == 2
        assert {str(r["seed"]): r["benefit"] for r in cell["pairs"]} == \
            audit["comparisons"][question]["paired_candidate_minus_reference"]
        costs = compute["comparisons"][question]["compute_budget"]
        assert costs["strict_spend_match"] is False
        result[question] = {"development": cell, "archived_development_cost": costs}
    return {"scope": analyzed["scope"], "authenticated_development_owners": len(ids),
            "artifacts": {"trial_audit": file_sha(trial_path), "compute_audit": file_sha(compute_path),
                          "selected": file_sha(selected), "ownership": digest(ids)},
            "results": result}


def check_saved_gpu_ownership(directory):
    study_path = directory / "study-manifest.json"
    receipt_path = directory / "trial/trial__development__ordinary_kd__s0__104729/receipt.json"
    study = read(study_path)["development"]
    assert study["lane"] == "dev" and study["release_sha256"] == \
        "7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9"
    dev = read(receipt_path)["development"]
    ledger = {"metric": "language", "namespace": "wikitext2", "split": "development",
              "owner_sha256": study["owned_offsets_sha256"], "ledger_sha256": study["release_sha256"],
              "documents": [{"id": row["document_id"], "group": row["source_group"],
                             "owned_range": [1, row["tokens"]]} for row in study["rows"]]}
    owners, rows = owner_roster(ledger)
    observed = [{"id": row["id"], "count": row["owned_targets"]} for row in dev["documents"]]
    independently_counted = sum(row["tokens"] - 1 for row in study["rows"])
    assert len(owners) == independently_counted == dev["valid_tokens"] == 129276
    assert digest(owners) == dev["owned_key_sha256"] == ledger["owner_sha256"]
    assert [row["id"] for row in observed] == list(rows)
    assert len({row["group"] for row in rows.values()}) == len(rows) == 32
    for row in observed:
        assert row["count"] == rows[row["id"]]["owned_range"][1] - 1
    return {"scope": "development ownership only", "document_count": len(rows),
            "valid_tokens": len(owners), "context_windows_in_manifest": study["windows"],
            "owner_sha256": ledger["owner_sha256"], "ledger_sha256": ledger["ledger_sha256"],
            "study_manifest_sha256": file_sha(study_path), "receipt_sha256": file_sha(receipt_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mnist-archive", type=Path)
    parser.add_argument("--wikitext-ownership-archive", type=Path)
    args = parser.parse_args()
    output = {"synthetic": check_synthetic()}
    if args.mnist_archive:
        output["mnist"] = check_vision(args.mnist_archive)
    if args.wikitext_ownership_archive:
        output["wikitext2"] = check_saved_gpu_ownership(args.wikitext_ownership_archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
