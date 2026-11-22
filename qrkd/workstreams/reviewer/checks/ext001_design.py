"""Independent exact comparison of the EXT-001 registered shot accounting rules."""
from fractions import Fraction
from itertools import combinations, product
import json
import subprocess
import types

REF = "75073848422e050ec40db3c55a1b5d9356d5be78"
PATH = "workstreams/quantum_extensions/check_ext001_accounting.py"
code = subprocess.check_output(["git", "show", REF + ":" + PATH])
subject = types.ModuleType("review_ext001_subject")
exec(compile(code, PATH, "exec"), subject.__dict__)
levels = (64, 256, 1024, 4096)
seeds = (127, 257, 521)
subsets = [set(combo) for k in range(4) for combo in combinations(seeds, k)]
passing = [s for s in subsets if len(s) >= 2]


def counts(b, q, reuse, local):
    # Each raw input angle occurs once per wire-channel upload, G=16.
    # For fidelity, one return test uses a whole ordered overlap, and the
    # shifted derivative has 16 positions on each side, each with two signs.
    # For local readout, every state can reuse X,Y,Z shots across all pairs.
    if local:
        return q * b * (3 * reuse + 3 * reuse + 16 * 2 * 3 * reuse + 3)
    return q * (b * (b - 1) // 2) * (reuse + 2 * 16 * 2 * reuse + 1)


def masks(first, selected):
    # Every lower level passes one batch, and every higher level passes all.
    return {level: (selected if level == first else ({seeds[0]} if level < first else set(seeds)))
            for level in levels}


def scenarios():
    for b, q, local in product(range(8, 25), levels, (False, True)):
        assert subject.costs(b, q, local) == (counts(b,q,1,local), counts(b,q,10,local))
    shot_cells = 0
    for b, qp, qc in product(range(8, 25), levels, levels):
        # Closed decision boundary for n=4,r=2 and the registered batch range.
        # Student and cold teacher settings are 105B vs 33B(B-1).
        check = 210 * qc <= 33 * (b - 1) * qp
        assert check == (qc <= qp)
        assert check == (2*counts(b,qc,1,True) <= counts(b,qp,1,False))
        shot_cells += 1
    trials = 0
    for row_counts in ((8,16,24),(24,8,16),(24,24,24)):
        rows = dict(zip(seeds, row_counts))
        for qp, qc, pmask, cmask, alignment in product(levels, levels, passing, passing, subsets):
            expected = tuple(seed for seed in seeds if seed in pmask & cmask & alignment and qc <= qp)
            decision, observed = subject.adjudicate(rows, masks(qp,pmask), masks(qc,cmask), alignment)
            assert observed == expected and decision == ("pass" if len(expected) >= 2 else "fail")
            trials += 1
    none = {level: {seeds[0]} for level in levels}
    for qp,qc in ((none,none), (masks(64,set(seeds)),none), (none,masks(64,set(seeds)))):
        assert subject.adjudicate(dict.fromkeys(seeds,24),qp,qc,set(seeds))[0].startswith("unresolved")
    for partial in subsets[:-1]:
        assert subject.adjudicate(dict.fromkeys(partial,24),none,none,set(seeds))[0].startswith("pending")
    return {"registered_cost_cells": shot_cells, "setting_counts_checked": 17*4*2,
            "joint_mask_cases": trials, "censor_cases": 3, "uninformative_cases": 7,
            "cold_parent_candidate_at_24_64": [counts(24,64,1,x) for x in (False,True)],
            "ten_use_parent_candidate_at_24_64": [counts(24,64,10,x) for x in (False,True)]}


def readouts():
    # Orthogonal computational GHZ phases cannot be separated by these readouts.
    # Orthogonal same-parity basis states |0000> and |1111> have zero local
    # overlaps and identical ZZ expectations on all neighbors.
    def projected(dot_sum, edge_sum):
        local = (1 + Fraction(dot_sum, 4)) / 2
        parity = (1 + Fraction(edge_sum, 3)) / 2
        return local, (local + parity) / 2
    assert projected(0,3) == (Fraction(1,2), Fraction(3,4))
    assert projected(-4,3) == (0, Fraction(1,2))
    return {"orthogonal_ghz_full_hs1_hs1zz": [0,"1/2","3/4"],
            "opposite_basis_full_hs1_hs1zz": [0,0,"1/2"]}


res = {"accounting": scenarios(), "readout_witnesses": readouts(),
       "d1_a1_tie_cycle": {"equal_signal": ["A","B","C"], "cold": {"A":100,"B":None,"C":50},
                           "pairwise_precedes": [["A","B"],["B","C"],["C","A"]]}}
print(json.dumps(res, indent=2))
