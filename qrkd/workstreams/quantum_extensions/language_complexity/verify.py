"""Small deterministic path-transfer, gate-shift and resource-count checks. Python stdlib."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIGNED = "887a3160f0d2bb85e6d1c635fc97f1a04da85102"


def ry(a, out, inp):
    if out == inp:
        return math.cos(a/2)
    return math.sin(a/2) * (1 if out else -1)


def state(angles):
    """Direct little-endian gate application, without common-suffix cancellation."""
    n = len(angles[0])
    psi = [1.] + [0.] * (2**n-1)
    for block in angles:
        for q, angle in enumerate(block):
            mask = 1 << q
            for i in range(2**n):
                if i & mask:
                    continue
                x, y = psi[i], psi[i+mask]
                psi[i] = ry(angle, 0, 0)*x + ry(angle, 0, 1)*y
                psi[i+mask] = ry(angle, 1, 0)*x + ry(angle, 1, 1)*y
        for q in range(n-1):
            after = psi.copy()
            for i, v in enumerate(psi):
                after[i ^ (((i >> q) & 1) << (q+1))] = v
            psi = after
    return psi


def fidelity(a,b):
    return math.fsum(x*y for x,y in zip(state(a),state(b)))**2


def parity(a,b):
    """Contract all d-1 interior prefix parity bits on each branch."""
    depth,n = len(a),len(a[0])
    if depth == 1:
        return math.prod(math.cos((x-y)/2)**2 for x,y in zip(a[0],b[0]))
    k = depth-1
    labels = list(itertools.product((0,1),repeat=2*k))
    weights = [1.] + [0.]*(len(labels)-1)
    for q in range(n):
        after = [0.]*len(weights)
        for prior, w in zip(labels,weights):
            for idx, current in enumerate(labels):
                amp = ry(b[-1][q]-a[-1][q],current[k-1],current[-1])
                for start,blocks in ((0,a),(k,b)):
                    last = 0
                    for layer in range(k):
                        bit = current[start+layer]
                        amp *= ry(blocks[layer][q],bit ^ prior[start+layer],last)
                        last = bit
                after[idx] += w*amp
        weights = after
    return math.fsum(weights)**2


def gate_shift(a,b,q):
    total = 0.
    for layer in range(len(a)):
        plus,minus = [row.copy() for row in a],[row.copy() for row in a]
        plus[layer][q] += math.pi/2
        minus[layer][q] -= math.pi/2
        total += (fidelity(plus,b)-fidelity(minus,b))/2
    return total


def run():
    gen = random.Random(942761)
    checks = []
    for d in (1,2,3):
        for n in (1,3,5):
            x,y = ([gen.uniform(-1.7,1.7) for _ in range(n)] for _ in range(2))
            a,b = [x.copy() for _ in range(d)],[y.copy() for _ in range(d)]
            score_error = abs(parity(a,b)-fidelity(a,b))
            grad_errors = []
            for q in range(n):
                h = 1e-5
                plus,minus = [r.copy() for r in a],[r.copy() for r in a]
                for layer in range(d):
                    plus[layer][q] += h
                    minus[layer][q] -= h
                finite = (parity(plus,b)-parity(minus,b))/(2*h)
                grad_errors.append(abs(gate_shift(a,b,q)-finite))
            assert score_error < 1e-12 and max(grad_errors) < 2e-8
            checks.append(dict(d=d,n=n,value_error=score_error,max_derivative_error=max(grad_errors)))
    hashes = {}
    for path in ("workstreams/reviewer/language_efficiency/CPU_REVIEW.json",
                 "workstreams/reviewer/language_efficiency/cpu_costs.json",
                 "workstreams/reviewer/language_efficiency/jacobian.json",
                 "workstreams/tensor_networks/tn004/algorithm.md",
                 "workstreams/tensor_networks/tn004/winners.csv",
                 "workstreams/tensor_networks/tn004/summary.json"):
        raw = subprocess.check_output(["git","show",SIGNED+":"+path],cwd=ROOT)
        hashes[path] = hashlib.sha256(raw).hexdigest()
    tape = json.loads((HERE.parent/"language_efficiency_cost/result.json").read_bytes())
    relation_path = "workstreams/reviewer/milestone1/relation_schedule.json"
    relation_raw = subprocess.check_output(["git","show","3719c1d61fd13009a53454e98c65ee8caaffc2b8:"+relation_path],cwd=ROOT)
    hashes[relation_path] = hashlib.sha256(relation_raw).hexdigest()
    relation = json.loads(relation_raw)
    edges = []
    for seed,row in tape["seed_tapes"].items():
        short = 4*row["logical_steps"]-row["pair_occurrences"]
        assert short in (0,2) and len(relation[seed]["short_steps"]) == short//2
        assert relation[seed]["pair_occurrences"] == row["pair_occurrences"]
        two_anchor_steps = short//2
        full = row["logical_steps"]-two_anchor_steps
        edges.append(dict(seed=seed,four_anchor_steps=full,two_anchor_steps=two_anchor_steps,
                          distinct_nonself_edges=3*full+two_anchor_steps))
    totals = []
    for d in (1,2):
        n,m=4,3
        shift = (2*n if d==1 else 4*d*n)*m
        settings = 2*m + shift
        shots = math.ceil(math.log(2*settings/.05)/(2*.01**2))
        totals.append(dict(d=d,n=n,p_occurrences=4,m_distinct=m,pooled_per_stream=4*n,
                           program_rotations_per_shot=(2*d-1)*n,program_cnots_per_shot=2*(d-1)*(n-1),
                           forward_settings=2*m,student_shift_settings=shift,total_settings=settings,
                           uniform_pointwise_abs_tolerance=.01,family_failure_probability=.05,
                           sufficient_iid_shots_per_setting=shots,sufficient_total_shots=settings*shots))
    return {"cpu_signed_commit":SIGNED,"bound_source_sha256":hashes,"synthetic_checks":checks,
            "tied_pooled_student_partial_checks":sum(c["n"] for c in checks),
            "train_tape_counts":edges,"illustrative_estimator_counts":totals,
            "actual_quantum_calls":0,"actual_lm_training_calls":0}


if __name__ == "__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
