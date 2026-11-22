"""Paired inference on a supplied complete panel; no model, source or official data access."""
import math
from scipy.stats import t
from recipe import P


def interval(values, input_magnitude=1.):
    import statistics
    if len(values) != P["analysis"]["required_pairs"] or not all(math.isfinite(x) for x in values):
        raise ValueError("Five finite paired seed differences required")
    m, sd = statistics.mean(values), statistics.stdev(values)
    delta = t.ppf(1-(1-P["analysis"]["confidence"])/(2*P["analysis"]["family_size"]), len(values)-1)*sd/math.sqrt(len(values))
    lo, hi = m-delta, m+delta
    threshold = P["analysis"]["materiality_nats"]
    tolerance = 16*math.ulp(max(1., input_magnitude, abs(lo), abs(hi)))
    if tolerance >= threshold/10:
        raise ValueError("Insufficient arithmetic resolution for the effect threshold")
    def equal(x):
        return abs(x-threshold) <= tolerance
    decision = ("supported" if lo>threshold and not equal(lo) else
                "benefit below threshold" if hi<threshold and not equal(hi) else "unresolved")
    return {"effects_nats": values, "mean": m, "sample_sd": sd, "simultaneous_interval": [lo,hi],
            "geometric_ppl_ratio": math.exp(m), "decision": decision}


def compare(rows):
    by_key = {(r["corpus"],r["seed"],r["arm"]): r for r in rows}
    expected = {(c,s,a) for c in P["corpus_order"] for s in P["paired_seeds"] for a in P["arm_order"]}
    if len(rows) != len(expected) or set(by_key) != expected:
        raise ValueError("Complete 165 distinct endpoints required")
    results = []
    for c in P["corpus_order"]:
        data = [r for r in rows if r["corpus"] == c]
        if len({(r["owned_targets"],r["owned_key_sha256"]) for r in data}) != 1:
            raise ValueError("Endpoints have different target populations")
        if any(r["owned_targets"]<1 or not math.isfinite(r["nll_sum"]) or r["nll_sum"]<0 for r in data):
            raise ValueError("Invalid NLL or denominator")
        for arm, ref in P["analysis"]["primary_references"].items():
            values = [(by_key[c,s,ref]["nll_sum"]-by_key[c,s,arm]["nll_sum"])/by_key[c,s,arm]["owned_targets"]
                      for s in P["paired_seeds"]]
            results.append(dict(corpus=c, method=arm, reference=ref, **interval(values, max(r["nll_sum"]/r["owned_targets"] for r in data if r["arm"] in (arm,ref)))))
    return results


if __name__ == "__main__":
    import argparse, json
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    print(json.dumps(compare(json.loads(p.parse_args().panel.read_bytes())), indent=2, allow_nan=False))
