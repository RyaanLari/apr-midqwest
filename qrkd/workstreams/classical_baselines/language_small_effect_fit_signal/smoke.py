"""Full-dose synthetic custody and fitting-loss checks for reduce.py."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import reduce as reducer

HERE = Path(__file__).resolve().parent
ROSTER_REF = "139f918:workstreams/tensor_networks/language_small_effect_roster/roster.json"
WITNESS_REF = "1a6da820:workstreams/experiments/language_utility/analysis/training-witness.json"
LOCK_REF = "babad63:research/protocols/W2-SMALL-R1-C-count-lock.json"


def blob(ref):
    return subprocess.check_output(["git", "show", ref], cwd=HERE)


def write_json(path, body):
    raw = json.dumps(body).encode("utf8")
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def attempt(step, ordinal, charged, expected, pairs, huber, scale, skipped=False):
    graph = {"keys": [], "pairs": pairs, "triples": []}
    weight = .025 * (huber if huber is not None else 0.)
    targets = expected["owned_targets"]
    after = scale / 2 if skipped else scale
    return {
        "logical_step": step, "arm_attempt": ordinal, "charged_attempt": charged,
        "owned_targets": targets, "batch_sha256": expected["batch_sha256"],
        "reference_relation_sha256": expected["relation_sha256"], "pair_occurrences": len(pairs),
        "values": {
            "task_ce_sum": 8 * targets, "kd_sum": 2 * targets, "valid_targets": targets,
            "optimizer_applied": not skipped, "scale_before": scale, "scale_after": after,
            "objective": 5 + weight,
            "relation": {**graph, "raw_losses": {} if huber is None else {"relation": huber}},
        },
        "observation": {
            "adam_step_before": step - 1, "adam_step_after": step - 1 if skipped else step,
            "amp_before": {"scale": scale, "backoff_factor": .5},
            "amp_after": {"scale": after, "backoff_factor": .5},
            "amp_found_inf": [["cuda:0", float(skipped)]],
            "optimizer_step_calls": int(not skipped), "outcome": "amp_skip" if skipped else "applied",
            "retry_rng_hashes": {"cpu": "a" * 64, "cuda": "b" * 64} if skipped else None,
        },
    }


def step_specs(witness):
    out = []
    for original in witness["steps"]:
        pairs = [(0, 1), (1, 2), (0, 1), (2, 3)][:original["pair_occurrences"]]
        graph = {"keys": [], "pairs": pairs, "triples": []}
        out.append(({**original, "relation_sha256": reducer.scientific_digest(graph)}, pairs))
    return out


def write_sealed_arm(root, seed, index, charged, specs):
    directory = root / "escrow" / f"seed-{seed}" / reducer.ARM
    directory.mkdir(parents=True)
    scale = 65536.
    retry = index == 1
    rows = []
    for expected, pairs in specs:
        step = expected["step"]
        huber = 0. if step == 17 else index / 100 + step / 10000
        if retry and step == 17:
            rows.append(attempt(step, len(rows) + 1, charged + len(rows), expected, pairs, huber, scale, True))
            scale /= 2
        rows.append(attempt(step, len(rows) + 1, charged + len(rows), expected, pairs, huber, scale))
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (directory / "fit-attempts.jsonl").write_bytes(raw)
    seal = {
        "seed": seed, "arm": reducer.ARM, "scientific_updates": 127,
        "owned_training_targets": 32976, "relation_occurrences": 507,
        "physical_attempts": len(rows), "physical_training_target_presentations": sum(r["owned_targets"] for r in rows),
        "verified_amp_skips": int(retry), "initialization_sha256": f"{seed:064x}",
        "teacher_sha256": "d" * 64, "fit_attempts_sha256": sha256(raw).hexdigest(),
    }
    write_json(directory / "fit-receipt.json", {**seal, "fit_tape_sha256": reducer.TAPE,
                                               "ownership_sha256": reducer.OWNERS, "coefficient": .025})
    return seal


def run():
    roster_raw, witness_raw, lock_raw = (blob(ref) for ref in (ROSTER_REF, WITNESS_REF, LOCK_REF))
    assert [sha256(raw).hexdigest() for raw in (roster_raw, witness_raw, lock_raw)] == [
        reducer.ROSTER_SHA, reducer.WITNESS_SHA, reducer.LOCK_SHA]
    roster, witness, lock = (json.loads(raw) for raw in (roster_raw, witness_raw, lock_raw))
    specs = step_specs(witness)
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        roster_path, lock_path = root / "roster.json", root / "count-lock.json"
        roster_path.write_bytes(roster_raw)
        lock_path.write_bytes(lock_raw)
        witness_sha = write_json(root / "fit-witness.json", {**witness, "steps": [e for e, _ in specs]})
        public = {
            "execution_id": reducer.EXECUTION, "status": "complete", "source_sha256": reducer.SOURCE,
            "pairs_completed": 8, "arms_completed": 16, "development_values_released": False,
        }
        seals, charge = [], 1
        for item in roster["pilot"]:
            seed, index = item["master_seed"], item["index"]
            for arm in item["arm_order"]:
                seal = (write_sealed_arm(root, seed, index, charge, specs) if arm == reducer.ARM else
                        dict(seed=seed, arm=arm, physical_attempts=127))
                seals.append(seal)
                charge += seal["physical_attempts"]
        status_sha = write_json(root / "public-status.json", {**public, "sealed_arms": seals,
                                                            "physical_attempts_precharged": charge - 1})
        # The synthetic evidence deliberately changes only the witness's graph preimages.
        start = time.process_time()
        with patch.object(reducer, "WITNESS_SHA", witness_sha):
            result = reducer.reduce(root, roster_path, lock_path, status_sha)
        assert time.process_time() - start < 30
        total = result["total"]
        scopes = total["applied_step_weighted_windows"]
        assert total["applied_owned_training_targets"] == 263808
        assert total["precharged_training_attempts"] == 1017 and total["verified_amp_skips"] == 1
        assert total["physical_training_target_presentations"] == 263808 + witness["steps"][16]["owned_targets"]
        full = scopes["all"]
        assert full["applied_steps"] == 1016 and full["nonempty_zero_huber_steps"] == 8
        assert full["positive_huber_steps"] == 1008 and full["empty_graph_steps"] == 0
        assert full["ordered_pair_occurrences"] == 4056 and full["sum_per_step_distinct_undirected_pairs"] == 3040
        assert full["ordered_occurrences_on_positive_huber_steps"] == 4056 - 8 * 4
        assert [scopes[k]["ordered_pair_occurrences"] for k in ("first", "middle", "last")] == [1344, 1376, 1336]
        assert [scopes[k]["owned_training_targets"] for k in ("first", "middle", "last")] == [87640, 88992, 87176]
        summaries = [index / 100 + step / 10000 if step != 17 else 0.
                     for index in range(1, 9) for step in range(1, 128)]
        center = sorted(summaries)
        median_expected = (center[507] + center[508]) / 2
        assert full["raw_mean_huber_nonempty_graphs"]["median"] == median_expected
        assert abs(full["weighted_auxiliary_divided_by_base"]["median"] - median_expected * .025 / 5.) < 1e-17
        selected = seals[0]
        if selected["arm"] != reducer.ARM:
            selected = seals[1]
        trace = root / "escrow" / f"seed-{selected['seed']}" / reducer.ARM / "fit-attempts.jsonl"
        trace.write_bytes(trace.read_bytes() + b"\n")
        with patch.object(reducer, "WITNESS_SHA", witness_sha):
            try:
                reducer.reduce(root, roster_path, lock_path, status_sha)
            except ValueError as error:
                assert "terminal seal" in str(error)
            else:
                raise AssertionError("A changed attempt log was unexpectedly accepted")

    empty_graph = {"keys": [], "pairs": [], "triples": []}
    empty_witness = {"step": 1, "owned_targets": 17, "batch_sha256": "a" * 64,
                     "relation_sha256": reducer.scientific_digest(empty_graph), "pair_occurrences": 0}
    empty_row = attempt(1, 1, 1, empty_witness, [], None, 65536.)
    empty, _ = reducer.relation_stats(empty_row, empty_witness, "one empty synthetic graph")
    zero = reducer.Update(2, 17, 5., 0., 2, 1)
    distinction = reducer.statistics([empty, zero])["all"]
    assert distinction["empty_graph_steps"] == distinction["nonempty_zero_huber_steps"] == 1
    assert distinction["raw_mean_huber_nonempty_graphs"] == dict(min=0., median=0., max=0.)
    broken = attempt(1, 1, 1, empty_witness, [], None, 65536., True)
    broken["observation"]["optimizer_step_calls"] = 1
    try:
        reducer.amp_stats(broken, 1, None, "synthetic false skip")
    except ValueError as error:
        assert "Unverified AMP skip" in str(error)
    else:
        raise AssertionError("A skipped attempt with an optimizer callback was accepted")
    assert lock["pilot_n"] == 8
    print("Full 8x127 synthetic fitting ledger, one retry, exact zeros/empty graphs and hash refusal passed.")


if __name__ == "__main__":
    run()
