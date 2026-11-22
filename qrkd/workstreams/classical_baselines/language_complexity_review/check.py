"""Independent synthetic checks of the signed language circuit complexity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PRODUCER = "71c70757cc749b139975396fe5a2208935d13f9d"
GPU = "b37aacd"
GPU_ROOT = "workstreams/reviewer/language_efficiency"


def git_blob(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rot(theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    return np.array(((c, -s), (s, c)))


def state(angles, trim=False):
    """Kronecker local layers and an explicit classical prefix-XOR permutation."""
    d, n = angles.shape
    labels = np.arange(2**n)
    wire = np.arange(n)[::-1]
    bits = (labels[:, None] >> wire) & 1
    output = np.bitwise_xor.accumulate(bits, axis=1) @ (2**wire)
    psi = np.eye(1, 2**n, dtype=angles.dtype).ravel()
    for layer in range(d):
        gates = np.array([[1]])
        for q in range(n):
            gates = np.kron(gates, rot(angles[layer, q]))
        psi = gates @ psi
        if not trim or layer < d-1:
            psi = psi[np.argsort(output)]
    return psi


def fidelity(a, b):
    return (state(a) @ state(b))**2


def amplitude_transfer(a, b):
    """Independent vectorized boundary contraction, including non-tied layer angles."""
    depth, width = a.shape
    k = depth-1
    if k == 0:
        return np.prod(np.cos((a[0]-b[0])/2))
    bits = np.indices((2,)*(2*k)).reshape(2*k, -1).T
    incoming = np.concatenate((np.zeros((len(bits), 1), dtype=int), bits[:, :k-1]), axis=1)
    incoming_b = np.concatenate((np.zeros((len(bits), 1), dtype=int), bits[:, k:-1]), axis=1)
    pre_cnot = bits[:, None, :] ^ bits[None, :, :]
    env = np.eye(1, len(bits), dtype=np.result_type(a,b)).ravel()
    for q in range(width):
        final = rot(b[-1,q] - a[-1,q])[bits[:,k-1], bits[:,-1]]
        terms = np.broadcast_to(final, (len(bits),len(bits))).copy()
        for l in range(k):
            terms *= rot(a[l,q])[pre_cnot[:,:,l], incoming[:,l][None,:]]
            terms *= rot(b[l,q])[pre_cnot[:,:,k+l], incoming_b[:,l][None,:]]
        env = env @ terms
    return env.sum()


def shifts(a, b, wire, role):
    args = (a,b)
    total = 0.
    for layer in range(len(a)):
        paired = [args[role].copy() for _ in (0,1)]
        paired[0][layer,wire] += math.pi/2
        paired[1][layer,wire] -= math.pi/2
        frozen = tuple(args[1-role] for _ in (0,1))
        ua, ub = (paired,frozen) if role == 0 else (frozen,paired)
        total += (fidelity(ua[0],ub[0])-fidelity(ua[1],ub[1]))/2
    return total


def cuts(psi, n, d):
    result = []
    for k in range(1,n):
        rank = np.linalg.matrix_rank(psi.reshape(2**k,2**(n-k)), tol=1e-11)
        bound = 2**min(k,n-k,d)
        assert rank <= bound, (n,k,d,rank,bound)
        result.append(int(rank))
    return result


def matrices():
    gen = np.random.default_rng(20261122)
    results = []
    for d,n in ((1,1),(1,6),(2,3),(2,6),(3,2),(3,5),(4,2),(4,5)):
        a,b = gen.uniform(-2,2,size=(2,d,n))
        plain = fidelity(a,b)
        stripped = (state(a,True) @ state(b,True))**2
        transfer = amplitude_transfer(a,b)**2
        assert max(abs(plain-transfer), abs(plain-stripped)) < 2e-12
        errs = []
        for role in (0,1):
            for wire in range(n):
                first, second = a.astype(complex), b.astype(complex)
                (first,second)[role][:,wire] += 1e-25j
                truth = (fidelity(first,second).imag/1e-25).item()
                errors = (abs(shifts(a,b,wire,role) - truth),
                          abs(((amplitude_transfer(first,second)**2).imag/1e-25).item() - truth))
                errs.append(errors)
                assert max(errors) < 2e-12
        results.append(dict(wires=n,blocks=d,value_err=float(abs(plain-transfer)),
                            maximum_shift_error=float(max(x[0] for x in errs)),
                            maximum_transfer_tied_derivative_error=float(max(x[1] for x in errs)),
                            full_schmidt_rank=cuts(state(a),n,d), pre_suffix_schmidt_rank=cuts(state(a,True),n,d-1)))
    return results


def m1_angles(raw):
    n_bins, n_wires = 32, 4
    b = raw.shape[-1] // n_bins
    bins = raw.reshape(len(raw), n_bins, b).mean(axis=-1)
    return (bins / math.sqrt(n_bins)).reshape(len(raw),-1,n_wires).sum(axis=1)


def cyclic_angles(raw, n=4):
    return raw.reshape(len(raw),-1,n).sum(axis=1) / math.sqrt(raw.shape[-1])


def scores(angles, pair_list, depth):
    return np.array([fidelity(np.repeat(angles[[i]],depth,axis=0),np.repeat(angles[[j]],depth,axis=0))
                     for i,j in pair_list])


def gradient_check(depth):
    rng = np.random.default_rng(123456)
    s = rng.normal(size=(4,384))
    t = rng.normal(size=(4,768))
    edges = ((0,1),(1,2),(0,1),(2,3))
    unique = ((0,1),(1,2),(2,3))
    q = m1_angles(s)
    left, right = scores(q,edges,depth), scores(m1_angles(t),edges,depth)
    residual = left-right
    weighted = 0.025 / len(edges)
    angle_adjoints = np.zeros_like(q)
    for (i,j), err in zip(edges,residual):
        a,b = (np.repeat(q[[index]],depth,axis=0) for index in (i,j))
        for side, row in enumerate((i,j)):
            for wire in range(4):
                angle_adjoints[row,wire] += weighted*err*shifts(a,b,wire,side)
    def loss(x):
        # Within the domain of exact probability scores, Huber delta 1 is quadratic.
        return weighted * ((scores(m1_angles(x),edges,depth)-right)**2).sum()/2
    raw_trials = []
    for r,c in ((0,0),(0,1),(0,12),(1,48),(2,383),(3,200)):
        point = s.astype(complex)
        point[r,c] += 1e-25j
        expected = loss(point).imag/1e-25
        actual = angle_adjoints[r,(c//12)%4] / (12*math.sqrt(32))
        raw_trials.append(abs(expected-actual))
    assert max(raw_trials) < 1e-13
    distinct = 0.025 * float(np.mean((scores(q,unique,depth)-scores(m1_angles(t),unique,depth))**2))/2
    assert not math.isclose(loss(s),distinct,rel_tol=1e-5)
    return dict(blocks=depth, weighted_huber_loss=float(loss(s)), dedup_without_weights=distinct,
                signed_raw_derivative_checks=len(raw_trials), max_raw_derivative_abs_error=float(max(raw_trials)))


def negative_controls():
    out = {}
    for width in (384,768):
        impulse = np.eye(3,width)[[0,1]].copy()
        m1 = scores(m1_angles(impulse),[(0,1)],1)[0]
        old = scores(cyclic_angles(impulse),[(0,1)],1)[0]
        assert abs(m1 - 1) < 1e-14 and old < 1-1e-6
        witness = np.vstack([impulse[0],np.zeros(width)])
        real_score = scores(m1_angles(witness),[(0,1)],1)[0]
        wrong_score = scores(cyclic_angles(witness),[(0,1)],1)[0]
        assert not math.isclose(real_score,wrong_score,rel_tol=1e-6)
        out[str(width)] = {"two_impulses_same_actual_bin": float(m1), "two_impulses_in_incorrect_map": float(old),
                           "single_impulse_vs_zero_actual": float(real_score),
                           "single_impulse_vs_zero_incorrect_map": float(wrong_score),
                           "m1_raw_coefficient": 1/((width//32)*math.sqrt(32)),
                           "misstated_raw_coefficient": 1/math.sqrt(width)}
    a,b = np.full((2,1),.43),np.full((2,1),-.11)
    tied = shifts(a,b,0,0)
    incorrect_simultaneous = float((fidelity(a+math.pi/2,b)-fidelity(a-math.pi/2,b))/2)
    assert abs(tied) > .5 and abs(incorrect_simultaneous) < 1e-15
    ghz = np.array([[math.pi/2,0.,0.,0.,0.,0.]])
    psi = state(ghz)
    a_qubit = psi.reshape(2,-1)
    full_rho = a_qubit @ a_qubit.T
    trimmed = state(ghz,True).reshape(2,-1)
    tr_rho = trimmed @ trimmed.T
    out["counterexamples"] = {"incorrect_simultaneous_tied_shift": incorrect_simultaneous,
                              "correct_tied_shift": tied, "full_ghz_cut_ranks": cuts(psi,6,1),
                              "front_wire_self_hs_full": float(np.trace(full_rho@full_rho)),
                              "front_wire_self_hs_trimmed": float(np.trace(tr_rho@tr_rho))}
    assert math.isclose(out["counterexamples"]["front_wire_self_hs_full"],.5)
    assert math.isclose(out["counterexamples"]["front_wire_self_hs_trimmed"],1.)
    return out


def shot_counts():
    return [{"d": d, "M": m, "total_iid_shots_sufficient": m*math.ceil(math.log(2*m/.05)/(2*.01**2))}
            for d,m in ((1,30),(2,102))]


def gpu_scope():
    raw = git_blob(GPU, f"{GPU_ROOT}/gpu_report.json")
    rel = json.loads(raw)
    envelope = json.loads(git_blob(GPU, f"{GPU_ROOT}/GPU_REVIEW.json"))
    assert sha(raw) == envelope["evidence_sha256"]["gpu_report.json"]
    assert rel["in_step_relation_share"] is None
    values = rel["whole_steps"]
    ratios = []
    for pair in rel["whole_step_pair_ratios"]:
        dense, alt = (pair[x] for x in ("dense","candidate"))
        repeats = [a/b for a,b in zip(values[dense]["wall_s"],values[alt]["wall_s"])]
        assert np.allclose(repeats,pair["wall_by_repeat"],atol=1e-15,rtol=0)
        ratios.append(dict(dense=dense, alternative=alt, full_step_speed_ratios=repeats))
    return {"review": GPU, "report_sha256": sha(raw), "device": rel["device"],
            "measured_full_steps": rel["measured_steps"], "full_step_ratios": ratios,
            "isolated_student_signed_vjp_speed_ratios": [m["wall_ratio"] for m in rel["micro"]],
            "relation_share_identified": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = {"producer_commit": PRODUCER, "width_depth": matrices(),
              "geometry_checks": negative_controls(), "weighted_gradient": [gradient_check(d) for d in (1,2)],
              "shooting": shot_counts(), "signed_gpu_scope": gpu_scope(), "numpy":np.__version__,
              "training_calls":0,"data_loads":0,"accelerator_calls":0}
    with args.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("passed independent complexity checks", args.output)


if __name__ == "__main__":
    main()
