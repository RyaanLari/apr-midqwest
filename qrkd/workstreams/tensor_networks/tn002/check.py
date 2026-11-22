"""Certify small integer-state cut ranks and compare them with binary64 SVD."""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import numerics


def rational_rank(matrix):
    """Gaussian elimination over Q. A nonzero pivot certifies a new dimension."""
    work = [[Fraction(v) for v in row] for row in matrix]
    rank = 0
    for column in range(len(work[0])):
        pivot = next((i for i in range(rank, len(work)) if work[i][column]), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        for row in work[rank + 1:]:
            if row[column]:
                ratio = row[column] / work[rank][column]
                for k in range(column, len(row)):
                    row[k] -= ratio * work[rank][k]
        rank += 1
        if rank == len(work):
            break
    return rank


def unnormalized_state(parameters, r, strip_final=False):
    """Operate on integer amplitudes. q0 is the most significant bit."""
    n = len(parameters)
    v = [1] + [0] * ((1 << n) - 1)
    for block in range(r):
        for wire, (p, q) in enumerate(parameters):
            stride = 1 << (n-1-wire)
            for first in range(0, len(v), 2*stride):
                for lo in range(first, first+stride):
                    hi = lo + stride
                    a, b = v[lo], v[hi]
                    v[lo], v[hi] = q*a-p*b, p*a+q*b
        if strip_final and block == r-1:
            break
        # The complete ascending staircase maps input bits to their prefix XORs.
        out = [0]*len(v)
        for i, amp in enumerate(v):
            prefix, destination = 0, 0
            for j in range(n-1, -1, -1):
                prefix ^= (i >> j) & 1
                destination = 2*destination + prefix
            out[destination] = amp
        v = out
    return v


def integer_matrix(v, n, cut):
    columns = 1 << (n-cut)
    return [v[j:j+columns] for j in range(0, len(v), columns)]


def compare(params, r, strip, cfg):
    n = len(params)
    v = unnormalized_state(params, r, strip)
    norm_sq = math.prod(p*p+q*q for p,q in params)**r
    assert sum(a*a for a in v) == norm_sq
    integer_unit = np.asarray(v, dtype=np.float64) / math.sqrt(norm_sq)
    angles = [2*math.atan2(p,q) for p,q in params]
    starter = numerics.encode_state(angles, n, r, final_entangler=not strip)
    reversed_axes = np.asarray(starter).reshape([2]*n).transpose().reshape(-1).real
    agreement = float(np.linalg.norm(reversed_axes - integer_unit))
    assert agreement <= cfg["state_l2_tolerance"]
    rows = []
    for k in range(1,n):
        exact = rational_rank(integer_matrix(v,n,k))
        spectrum = np.linalg.svd(reversed_axes.reshape(1 << k, -1), compute_uv=False)
        threshold_rank = int((spectrum > cfg["numeric_rank_threshold_absolute"]).sum())
        ceiling = 1 << min(r-int(strip),k,n-k)
        assert exact <= ceiling
        rows.append({"k":k, "exact_rank":exact, "ceiling":ceiling,
                     "float_threshold_rank":threshold_rank, "singular_values":spectrum.tolist()})
    return {"n":n, "r":r, "strip_final":strip, "rational_parameters":params,
            "normalized_state_l2_error":agreement, "all_cuts":rows}


def run():
    cfg = json.loads((ROOT/"research/protocols/TN-002-v1.json").read_text())
    all_rows = []
    for n in cfg["widths"]:
        families = [[(j+1,j+2) for j in range(n)],
                    [(1+(3*j+1)%7,1+(5*j+4)%7) for j in range(n)]]
        for family_id, params in enumerate(families):
            for r in cfg["repetitions"]:
                for strip in [False, True]:
                    result = compare(params, r, strip, cfg)
                    all_rows.append({"family":family_id, **result})
    source = unnormalized_state([(1,1), (1,1), (0,1), (0,1)],1)
    changed = [source[i ^ 1] if i & 8 else source[i] for i in range(16)]
    topology = {"n":4, "r":1, "k":2, "params":[[1,1],[1,1],[0,1],[0,1]],
                "before_extra_rank":rational_rank(integer_matrix(source,4,2)),
                "after_extra_rank":rational_rank(integer_matrix(changed,4,2)),
                "unnormalized_after_extra":integer_matrix(changed,4,2)}
    assert topology["before_extra_rank"] == 2 and topology["after_extra_rank"] == 4
    witnesses = []
    for row in all_rows:
        if row["r"] == 3 and not row["strip_final"]:
            for cut in row["all_cuts"]:
                if cut["exact_rank"] > 4:
                    witnesses.append({"n":row["n"], "family":row["family"], "k":cut["k"],
                                      "rank":cut["exact_rank"]})
    return {"protocol_id":cfg["protocol_id"],"rows":all_rows,
            "changed_topology":topology,"depth_three_rank_above_four":witnesses}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
