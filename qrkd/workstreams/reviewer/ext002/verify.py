"""Independent D1 screen audit. Reads immutable raw data and Git blobs only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from collections import Counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

VALIDATION = "faadbbaaaddcf8b4e5deb343d10fe29cb2333312"
LOCK = "03de26271ea61df0dadae49e7423a860d9b684f2"
FINAL = "ec6b87bd4e4eba1417160e5e34c6ba49d3a144ed"
DRAWS = (127, 257, 521)
GRID = (64, 256, 1024, 4096)


def blob(ref, path):
    return subprocess.check_output(["git", "show", ref + ":" + path])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angles(images, layout):
    images = images.astype(np.float64)
    _, _, h, w = images.shape
    tiles = [images[:, :, i*h//2:(i+1)*h//2, j*w//2:(j+1)*w//2].reshape(len(images), -1)
             for i in range(2) for j in range(2)]
    order = {"row_major": (0, 1, 2, 3), "snake": (0, 1, 3, 2), "permuted": (0, 3, 1, 2)}[layout]
    first = [tiles[i].mean(axis=1) for i in order]
    second = [np.sqrt((tiles[i]**2).mean(axis=1) + 1e-8) for i in order]
    pooled = np.stack(first + second, axis=1)
    return np.pi/2 * np.tanh(pooled / np.sqrt(1 + np.mean(pooled**2, axis=1, keepdims=True)))


def kern(images, method):
    a = angles(images, method["layout"])
    states = np.zeros((len(a), 16), dtype=complex)
    states[:, 0] = 1
    basis = np.arange(16)
    for _ in range(method["reps"]):
        local = np.ones((len(a), 1, 1), dtype=complex)
        for q in reversed(range(4)):
            y = a[:, q] + (a[:, 4+q] if method["axes"] == "YY" else 0)
            phase = np.ones(len(y)) if method["axes"] == "YY" else np.exp(-.5j*a[:, 4+q])
            c, s = np.cos(y/2), np.sin(y/2)
            u = np.stack((phase*c, -phase*s, phase.conj()*s, phase.conj()*c), axis=1).reshape(-1, 2, 2)
            local = np.einsum("bij,bkl->bikjl", local, u).reshape(len(a), 2*local.shape[1], -1)
        states = np.einsum("bij,bj->bi", local, states)
        for target in (1, 2, 3):
            control = 0 if method["edges"] == "star" else target-1
            states = states[:, basis ^ (((basis >> control) & 1) << target)]
    if method["readout"] == "fidelity":
        return np.abs(states @ states.conj().T)**2
    population = np.abs(states)**2
    signs = np.stack([1-2*((basis >> q) & 1) for q in range(4)], axis=1)
    bloch = []
    for q in range(4):
        low = basis[signs[:, q] == 1]
        element = (states[:, low].conj() * states[:, low + (1 << q)]).sum(axis=1)
        bloch.extend((2*element.real, 2*element.imag, population @ signs[:, q]))
    b = np.stack(bloch, axis=1)
    hs = .5 + (b @ b.T)/8
    if method["readout"] == "hs1":
        return hs
    zz = population @ (signs[:, :-1] * signs[:, 1:])
    return (hs + .5 + zz @ zz.T/6)/2


def classical_edges(images, method):
    a, b = np.split(angles(images, method["layout"]), 2, axis=1)
    sites = np.stack((np.sin(a), np.cos(a), np.sin(b), np.cos(b)), axis=2)
    links = np.einsum("bqi,bqj->bqij", sites[:, :-1], sites[:, 1:])
    feature = np.concatenate((sites.reshape(len(a), -1), links.reshape(len(a), -1)), axis=1)
    normalized = feature / np.linalg.norm(feature, axis=1, keepdims=True)
    return normalized @ normalized.T


def main(store):
    torch.set_num_threads(1)
    folder = store / "EXT-002-S1-20261122"
    bank = store / "BANK-001-B1-MNIST-20261122"
    data = lambda path: json.loads(path.read_bytes())
    manifest = data(folder/"manifest.json")
    for key, receipt in manifest["artifacts"].items():
        path = folder / key
        assert digest(path) == receipt["sha256"] and path.stat().st_size == receipt["bytes"]
    for older, newer in ((VALIDATION, LOCK), (LOCK, FINAL)):
        subprocess.run(["git", "merge-base", "--is-ancestor", older, newer], check=True)
    assert digest(folder/"nomination.json") == blob(LOCK, "workstreams/quantum_extensions/ext002/nomination.sha256").decode().strip()
    decision = data(folder/"nomination.json")
    ids = data(folder/"identities.json")["banks"]
    registry = json.loads(blob(FINAL, "research/specifications/extensions/EXT-001-R1.json"))["methods"]
    methods = {m["id"]: m for m in registry}
    labels = {row["key"]: row["label"] for row in data(bank/"validation.rows.json")}
    features = [np.load(bank/filename) for filename in ("validation.teacher.npz", "validation.student_004.npz")]
    indices = [{str(key): i for i, key in enumerate(z["keys"])} for z in features]
    raw = [z["values"].astype(np.float64) for z in features]
    tri = np.triu_indices(24, 1)
    worst = Counter()
    def check(tag, x, y, tol=5e-12):
        err = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        assert math.isfinite(err) and err <= tol, (tag, err, tol)
        worst[tag] = max(worst[tag], err)
    summaries = {}
    quality = {}
    costs = {}
    cells = Counter()
    approx = Counter()
    sim_shots = 0
    replicate_count = 0
    scored = {}
    late = {}
    for phase in ("validation", "late"):
        for p in sorted((folder/phase).glob("*.json")):
            c = data(p)
            mid, n, seed = c["method"], c["width"], c["seed"]
            m = methods[mid]
            cells[phase] += 1
            assert c["dirty"] == "" and c["identity_sha256"] == digest(folder/"identities.json")
            assert c["code_commit"] == (VALIDATION if phase == "validation" else LOCK)
            actual_ids = c["keys"]
            frozen = ids[c["bank"]]
            assert not set(actual_ids).intersection(frozen["landmarks"])
            if phase == "validation":
                assert actual_ids == frozen["validation"][str(seed)]
            else:
                assert not any(set(actual_ids).intersection(draw) for draw in frozen["validation"].values())
                late.setdefault(c["bank"], actual_ids)
                assert late[c["bank"]] == actual_ids
            ny = c["nystrom"]
            if max(ny["student_rmse"], ny["teacher_rmse"]) <= .02 and ny["relative"] <= .1 and ny["cosine"] >= .95:
                approx[phase + "_" + c["bank"]] += 1
            if "shot_grid" in c:
                g = c["shot_grid"]
                assert c["bank"] == "mnist" and phase == "validation" and g["physical_shots"] == 0
                pairs, rotations = len(tri[0]), 2*n*m["reps"]
                stu, tea = ((pairs*(1+4*rotations), pairs) if m["readout"] == "fidelity"
                            else (3*24*(2+2*rotations), 3*24))
                assert (stu, tea) == (g["settings_student"], g["settings_teacher"])
                for q in GRID:
                    row = g["levels"][str(q)]
                    reps = row["replicates"]
                    assert len(reps) == 16
                    replicate_count += len(reps)
                    rmse = [math.sqrt(sum(r[key] for r in reps)/len(reps))
                            for key in ("student_mse", "teacher_mse", "grad_rel_squared")]
                    check("replicate_rmse", rmse, [row["student_rmse"], row["teacher_rmse"], row["gradient_relative_rms"]])
                    good = max(rmse[:2]) <= .03 and rmse[-1] <= .25
                    assert good == row["pass_quality"]
                    cold, ten = (stu+tea)*q, (10*stu+tea)*q
                    assert (cold, ten, 16*cold) == (row["cold_shots"], row["ten_use_total"], row["simulated_shots"])
                    sim_shots += 16*cold
                    if n == 4:
                        quality[mid, q, seed] = good
                        costs[mid, q] = (cold, ten)
            if c["bank"] != "mnist" or n != 4 or phase != "validation":
                continue
            scored[str(p.relative_to(folder))] = digest(p)
            assert seed in DRAWS and len(actual_ids) == len(set(actual_ids)) == 24
            x, z = [src[[ix[k] for k in actual_ids]] for src, ix in zip(raw, indices)]
            yz = np.array([labels[k] for k in actual_ids])
            order = sorted(range(24), key=lambda i: actual_ids[i])
            perm = [None]*24
            for i, pos in enumerate(order):
                perm[pos] = order[(i+8) % 24]
            assert perm == c["permuted_label_source_positions"]
            same, rotated = [(a[:, None] == a[None, :])[tri] for a in (yz, yz[perm])]
            assert int(same.sum()) == c["matches"] and 0 < same.sum() < 276
            t, s = kern(x, m)[tri], kern(z, m)[tri]
            check("teacher_kernel", t, c["teacher_kernel"])
            check("student_kernel", s, c["student_kernel"])
            corr = lambda v, lab: float(np.corrcoef(v, lab)[0, 1])
            signal, perm_signal, edge = corr(t, same), corr(t, rotated), corr(classical_edges(x, m)[tri], same)
            check("pearson", [signal, perm_signal, corr(s, same), corr(s, rotated), edge],
                  [c["signal"]["teacher"], c["signal"]["teacher_permuted"], c["signal"]["student"],
                   c["signal"]["student_permuted"], c["classical"]["EDGE-TRIG"]["signal"]["teacher"]], 2e-10)
            check("sd", [t.std(), s.std()], [c["teacher"]["sd"], c["student"]["sd"]])
            loss = lambda v: float(.5*np.mean((kern(v, m)[tri]-t)**2))
            check("huber", loss(z), c["exact_relation_loss"])
            for j, initial in enumerate((941, 942)):
                d = torch.randn(z.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(initial)).numpy()
                d /= np.linalg.norm(d)
                fd = (loss(z+1e-4*d)-loss(z-1e-4*d))/2e-4
                check("raw_huber_difference_vs_autograd", fd, c["finite_differences"][j][1], 2e-9)
            assert math.isfinite(c["gradient_rms"]) and c["gradient_nonfinite_fraction"] == 0
            summaries[mid, seed] = (signal, perm_signal, edge, t.std(), s.std(), c["gradient_rms"])
    assert scored == decision["inputs"] and len(scored) == 24
    assert cells == {"validation": 54, "late": 18}
    assert sim_shots == manifest["simulated_shots"] and manifest["physical_shots"] == 0
    for a in range(3):
        for b in range(a):
            assert not set(ids["mnist"]["validation"][str(DRAWS[a])]).intersection(ids["mnist"]["validation"][str(DRAWS[b])])
    first = {}
    decisions = {}
    for mid, m in methods.items():
        rec = decision["records"][mid]
        mask = {q: [s for s in DRAWS if quality[mid, q, s]] for q in GRID}
        assert {str(q): seeds for q, seeds in mask.items()} == rec["quality_masks"]
        first[mid] = next((q for q in GRID if len(mask[q]) >= 2), None)
        q = first[mid]
        assert q == rec["first_grid"]
        if q:
            assert costs[mid, q] == (rec["first_cold"], rec["first_ten_total"])
        vals = [summaries[mid, s] for s in DRAWS]
        collapsed = any(sum(v[j] < bound for v in vals) >= 2 for j, bound in ((3,.001),(4,.001),(5,1e-8)))
        assert collapsed == rec["collapsed"] and rec["informative"] == all(math.isfinite(v[0]+v[1]) and v[5]>0 for v in vals)
        if m["criterion"] in ("ANCHOR", "NULL"):
            continue
        seeds_ok, deltas = [], []
        for s in DRAWS:
            v = summaries[mid, s]
            other = [summaries[m["parent"], s][0]]
            if m["criterion"] == "SPATIAL":
                other.append(summaries["EXT-YZ2-SHUFFLE-v1", s][0])
                other.extend(summaries[k,s][2] for k in ("EXT-YZ2-HS1ZZ-v1","EXT-YZ2-SHUFFLE-v1",mid))
            delta = v[0] - max(other)
            deltas.append(delta)
            margin = -.01 if m["criterion"] == "PROJECTION" else .01
            if delta >= margin and v[0] > v[1]:
                seeds_ok.append(s)
        check("paired_delta", deltas, rec["paired_differences"], 2e-10)
        assert seeds_ok == rec["signal_and_permutation"]
        admit = len(seeds_ok) >= 2
        if m["criterion"] == "PROJECTION":
            parent = m["parent"]
            qp = first[parent]
            common = [s for s in seeds_ok if quality[parent, qp, s] and quality[mid, q, s]
                      and costs[parent,qp][0] >= 2*costs[mid,q][0]]
            assert common == rec["deciding_seeds"]
            ratio = [costs[parent,qp][i]/costs[mid,q][i] for i in range(2)]
            check("cost_ratio", ratio, [rec["cold_ratio"],rec["ten_use_ratio"]])
            admit = len(common) >= 2
        eligible = bool(admit and not collapsed)
        assert eligible == rec["eligible"]
        decisions[mid] = {"eligible": eligible,"signal_permutation_seeds": seeds_ok,"teacher_sd": [float(v[3]) for v in vals]}
    assert len(decisions) == 6 and not any(v["eligible"] for v in decisions.values())
    assert decision["nominated"] == decision["eligible_order"] == []
    bad = data(folder/"broken_gradient.json")
    assert bad["teacher_derivative"] is None and bad["broken_loss_requires_grad"] and abs(bad["broken_derivative"]) == 0
    assert abs(bad["true_derivative"]-bad["finite_difference"]) < 1e-9 and abs(bad["finite_difference"]) > 1e-4
    return {"cells": dict(cells), "artifacts_verified": len(manifest["artifacts"]), "decision_inputs": len(scored),
            "independent_pair_values": 2*276*len(scored), "raw_directions": 2*len(scored),
            "simulated_shots": sim_shots, "physical_shots": manifest["physical_shots"],
            "replicate_records_reduced": replicate_count, "model_pilots_nominated": [],
            "first_grid": first, "projection_cold_ten_ratios": ratio, "maximum_errors": dict(worst),
            "nystrom_adequate": dict(approx), "decisions": decisions,
            "selection_sha256": digest(folder/"nomination.json"), "manifest_sha256": digest(folder/"manifest.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.artifacts), indent=2, allow_nan=False))
