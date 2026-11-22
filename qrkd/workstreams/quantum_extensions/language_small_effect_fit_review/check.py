"""Independent fit-only reader for the registered W2-SMALL-R1-P8-FIT estimands."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
import math
from statistics import median
import subprocess

SOURCE = "31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734"
WITNESS = "handoff/language-pair-coverage-v1/gmatch/runner/training-witness.json"
HISTORICAL = "handoff/language-minilm-v1/peer/w2-l2-r1-gpu/fit-attempts.jsonl"
ROSTER = "handoff/language-small-effect-v1/roster.json"
SECTIONS = {"all": (1, 127), "first": (1, 42), "middle": (43, 85), "last": (86, 127)}
EDGES = [[0, 1], [1, 2], [0, 1], [2, 3]]
OLD_JOURNAL_SHA = "7fb0ce1040290784a0948a8ef5f61ced773a27ee06348449933b3ed431869ec1"


def data(path, sha):
    raw = subprocess.check_output(["git", "show", SOURCE + ":" + path])
    assert sha256(raw).hexdigest() == sha
    return raw


def number(value):
    assert type(value) in (int, float) and math.isfinite(value)
    return float(value)


def graph_hash(relation):
    content = {k: relation[k] for k in ("keys", "pairs", "triples")}
    return sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def scalar(values, n):
    relation = values["relation"]
    pairs = relation["pairs"]
    terms = relation["raw_losses"]
    assert set(terms) == ({"relation"} if pairs else set())
    huber = number(terms["relation"]) if pairs else None
    assert huber is None or 0 <= huber <= .5
    # Exactly represent the archived FP scalars; round only at the published statistic.
    base = (Fraction(values["task_ce_sum"]) + Fraction(values["kd_sum"])) / (2*n)
    auxiliary = Fraction(huber) / 40 if huber is not None else Fraction()
    assert base > 0 and abs(float(base + auxiliary) - number(values["objective"])) <= 3.e-6
    return dict(B=float(base), H=huber, A=float(auxiliary), ratio=float(auxiliary/base))


def read_attempts(journal, witness):
    used, skipped, physical_targets = [], 0, 0
    charged = []
    for pos, row in enumerate(journal, 1):
        logical = len(used) + 1
        w = witness[logical - 1]
        value, observation = row["values"], row["observation"]
        n = row["owned_targets"]
        assert row["logical_step"] == w["step"] == logical
        assert row.get("arm_attempt", pos) == pos
        assert not charged or row["charged_attempt"] == charged[-1] + 1
        charged.append(row["charged_attempt"])
        assert n == value["valid_targets"] == w["owned_targets"] and row["batch_sha256"] == w["batch_sha256"]
        rel = value["relation"]
        pairs = rel["pairs"]
        assert pairs == [pair for pair in EDGES if pair[1] < len(rel["keys"])]
        assert graph_hash(rel) == row.get("reference_relation_sha256", w["relation_sha256"]) == w["relation_sha256"]
        assert len(pairs) == row.get("pair_occurrences", len(pairs)) == w["pair_occurrences"]
        assert observation["adam_step_before"] == logical - 1
        inf = [number(v) for _, v in observation["amp_found_inf"]]
        assert inf and min(inf) >= 0
        before, after = observation["amp_before"], observation["amp_after"]
        assert value["scale_before"] == before["scale"] and value["scale_after"] == after["scale"]
        physical_targets += n
        row_values = scalar(value, n)
        if observation["outcome"] == "applied":
            assert value["optimizer_applied"] is True and max(inf) == 0
            assert observation["optimizer_step_calls"] == 1 and observation["adam_step_after"] == logical
            used.append(dict(step=logical, owned=n, edges=len(pairs), distinct=len(set(tuple(sorted(q)) for q in pairs)), **row_values))
        else:
            assert observation["outcome"] == "amp_skip" and value["optimizer_applied"] is False
            assert observation["optimizer_step_calls"] == 0 and observation["adam_step_after"] == logical-1 and max(inf) > 0
            assert 0 < after["scale"] == before["scale"] * before["backoff_factor"] < before["scale"]
            rng = observation["retry_rng_hashes"]
            assert set(rng) == {"cpu","cuda"} and all(len(v) == 64 for v in rng.values())
            skipped += 1
    assert len(used) == len(witness)
    return used, {"applied": len(used), "physical": len(journal), "skips": skipped, "physical_targets": physical_targets}


def summarize(rows):
    here = {}
    for name, (lo, hi) in SECTIONS.items():
        group = [r for r in rows if lo <= r["step"] <= hi]
        counted = {v: sum(r[v] for r in group) for v in ("owned", "edges", "distinct")}
        nonzero = [r for r in group if r["H"] is not None and r["H"] > 0]
        stats = {}
        for field in ("B","H","A","ratio"):
            seq = [r[field] for r in group if r[field] is not None]
            stats[field] = [min(seq), median(seq), max(seq)] if seq else None
        here[name] = dict(steps=len(group), **counted, nonempty=sum(bool(r["edges"]) for r in group),
                          nonzero=len(nonzero), positive_occurrences=sum(r["edges"] for r in nonzero), stats=stats)
    return here


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("Corrupted fitting checkpoint passed")


def main():
    witness = json.loads(data(WITNESS, "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"))["steps"]
    raw = data(HISTORICAL, OLD_JOURNAL_SHA)
    journal = [json.loads(x) for x in raw.splitlines()]
    rows, counts = read_attempts(journal, witness)
    hist = summarize(rows)
    assert [(hist[k]["owned"], hist[k]["edges"], hist[k]["distinct"]) for k in SECTIONS] == [
        (32976,507,380),(10955,168,126),(11124,172,129),(10897,167,125)]
    # Actual historical journal schema plus the P8 RNG proof for a fabricated scaler backoff.
    retry = deepcopy(journal[0])
    v, o = retry["values"], retry["observation"]
    v["optimizer_applied"] = False
    v["scale_after"] = o["amp_after"]["scale"] = o["amp_before"]["scale"] / 2
    o.update(outcome="amp_skip", optimizer_step_calls=0, adam_step_after=0, amp_found_inf=[["cuda:0",1.]],
             retry_rng_hashes={"cpu":"1"*64,"cuda":"2"*64})
    # Give the skipped attempt an intentionally different H so accidental inclusion is observable.
    prior = v["relation"]["raw_losses"]["relation"]
    v["relation"]["raw_losses"]["relation"] = 0.
    v["objective"] -= .025*prior
    replay = [retry] + deepcopy(journal)
    for i,row in enumerate(replay,1):
        row["charged_attempt"] = row["arm_attempt"] = i
        if i > 1:
            row["values"]["scale_before"] /= 2
            row["values"]["scale_after"] /= 2
            row["observation"]["amp_before"]["scale"] /= 2
            row["observation"]["amp_after"]["scale"] /= 2
    repeated, physical = read_attempts(replay,witness)
    assert repeated == rows and physical == {"applied":127,"physical":128,"skips":1,"physical_targets":32976+319}
    for field, corrupt in (("optimizer_step_calls",1),("adam_step_after",1),("retry_rng_hashes",{})):
        bad = deepcopy(replay)
        bad[0]["observation"][field] = corrupt
        reject(lambda: read_attempts(bad,witness))
    values = dict(task_ce_sum=80.,kd_sum=24.,objective=6.5)
    empty = scalar({**values,"relation":{"pairs":[],"raw_losses":{}}},8)
    zero = scalar({**values,"relation":{"pairs":[[0,1]],"raw_losses":{"relation":0.}}},8)
    assert empty["H"] is None and zero["H"] == 0. and empty["A"] == zero["A"] == 0.
    reject(lambda: scalar({**values,"relation":{"pairs":[],"raw_losses":{"relation":0.}}},8))
    reject(lambda: scalar({**values,"relation":{"pairs":[[0,1]],"raw_losses":{}}},8))
    # Eight distinct synthetic trajectories have a pooled median different from
    # their median of medians, on exactly the same native graph/count tape.
    separated = []
    for seed_index in range(8):
        one_seed = deepcopy(journal)
        for step, attempt in enumerate(one_seed, 1):
            h = (.0 if step <= 64 else .25) if seed_index < 5 else .125
            vals = attempt["values"]
            vals["relation"]["raw_losses"]["relation"] = h
            vals["objective"] = ((vals["task_ce_sum"] + vals["kd_sum"]) /
                                 (2 * attempt["owned_targets"]) + .025 * h)
        separated.append(read_attempts(one_seed, witness)[0])
    pooled = summarize([row for seed in separated for row in seed])
    per_seed = [summarize(seed)["all"]["stats"]["H"][1] for seed in separated]
    assert median(per_seed) == 0 and pooled["all"]["stats"]["H"][1] == .125
    assert pooled["all"]["steps"] == 1016 and pooled["all"]["nonzero"] == 696
    assert [pooled[s]["steps"] for s in ("first","middle","last")] == [336,344,336]
    return {"source":SOURCE,"historical_fit_journal_sha256":OLD_JOURNAL_SHA,
            "historical_one_seed":hist,"historical_counts":counts,"synthetic_backoff_counts":physical,
            "synthetic_pooled_median":.125,"synthetic_median_of_seed_medians":0.,
            "synthetic_pooled_counts":[1016,696,336,344,336],"empty_and_numeric_zero_differ":True, "corrupt_retry_and_graph_cases_rejected":5,
            "pilot_field_or_endpoint_access":False}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
