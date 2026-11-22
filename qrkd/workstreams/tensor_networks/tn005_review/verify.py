"""Independent review of canonical Schmidt truncation. Uses dense oracles only at <=5 wires."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import psutil
psutil.Process().cpu_affinity([2])
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import truncated_mps as tm

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
RNG = np.random.default_rng(11323)
P = np.array([[1, 3], [0, 1], [2, 0], [1, 3], [3, 1], [2, 2]], dtype=np.int64)
C = np.array([0.5, -1.25, 0.8, -0.375, 0.25, -1.5])


def max_abs(a):
    return float(np.max(np.abs(a)))


def digest(p):
    b = p.read_bytes()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def check_hashes(canonical):
    found = {}
    for ref in sorted((ROOT / "research/evidence/retained").glob("tn005-*.json")):
        receipt = json.loads(ref.read_bytes())
        directory = canonical / receipt["canonical_directory"]
        actual = {p.relative_to(directory).as_posix(): digest(p) for p in directory.rglob("*") if p.is_file()}
        assert actual == receipt["files"]
        found[receipt["run_id"]] = actual
    assert sum(len(files) for files in found.values()) == 5
    return found


def vector(features, n, depth, projected, bound):
    if n > 5:
        raise ValueError("Dense diagnostic limited to five wires")
    angles = np.reshape(features, (-1, n)).sum(0)
    rotation = np.ones((1, 1))
    for angle in angles:
        c, s = np.cos(angle/2), np.sin(angle/2)
        rotation = np.kron(rotation, [[c, -s], [s, c]])
    state = np.zeros(2**n)
    state[0] = 1
    cnot = np.eye(4)[[0, 1, 3, 2]]
    for r in range(depth):
        state = rotation @ state
        if not projected and r == depth - 1:
            break
        for cut in range(n - 1):
            gate = np.kron(np.eye(2**cut), np.kron(cnot, np.eye(2**(n-cut-2))))
            state = gate @ state
            m = state.reshape(2**(cut+1), -1)
            if bound < min(m.shape):
                _, u = np.linalg.eigh(m @ m.T)
                keep = u[:, -bound:]
                state = (keep @ (keep.T @ m)).ravel()
                state /= np.linalg.norm(state)
    return state


def values(x, n, depth, measurement, budget):
    states = [vector(row, n, depth, measurement == "first_wire_hs", budget) for row in x]
    if measurement == "fidelity":
        return np.array([np.dot(states[i], states[j])**2 for i, j in P])
    densities = [s.reshape(2, -1) @ s.reshape(2, -1).T for s in states]
    return np.array([np.sum(densities[i] * densities[j]) for i, j in P])


def circuit_checks():
    out = []
    for n, depth, kind, budgets in [(4, 2, "fidelity", [1, 2]), (4, 1, "first_wire_hs", [1, 2]),
                                    (5, 3, "fidelity", [2, 4])]:
        x = RNG.uniform(-0.9, 0.9, size=(4, 2*n))
        xt, pt, ct = [torch.from_numpy(v.copy()) for v in (x, P, C)]
        spec = tm.KernelSpec(n, depth, kind)
        for budget in budgets:
            exe = tm.TruncationSpec(budget)
            obs = tm.pair_values(xt, pt, spec, exe)
            jac = tm.input_vjp(xt, pt, ct, spec, exe).numpy()
            reference = values(x, n, depth, kind, budget)
            grad = np.zeros_like(x)
            for index in np.ndindex(x.shape):
                h = 2.e-5
                step = np.zeros_like(x)
                step[index] = h
                grad[index] = sum(w*np.dot(C, values(x+t*step, n, depth, kind, budget))
                                  for t, w in [(-2, 1), (-1, -8), (1, 8), (2, -1)])/(12*h)
            ve = max_abs(obs.values.numpy()-reference)
            ge = max_abs(jac-grad)
            assert ve <= 5.e-11 and ge <= 5.e-7, (n, depth, kind, budget, ve, ge)
            out.append({"n": n, "depth": depth, "measurement": kind, "bond": budget,
                        "path": obs.metadata["execution_path"], "value_error": ve, "vjp_error": ge,
                        "reference_values": reference.tolist(), "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                        "fd_grad_norm": float(np.linalg.norm(grad)), "vjp_norm": float(np.linalg.norm(jac))})
    return out


def local_result(m, weight):
    matrix = torch.from_numpy(m.copy()).requires_grad_()
    q, center = tm._compress(matrix, tm.TruncationSpec(2), {"repetition": 0, "cut": 0}, True, [])
    result = q @ center
    grad, = torch.autograd.grad(result, matrix, torch.from_numpy(weight.copy()))
    return result.detach().numpy(), grad.numpy()


def contour_oracle(m, weight):
    # Circle center 4, radius 1. Contains both repeated eigenvalues 4 and excludes 0.25 and 0.
    gram = m @ m.T
    eye = np.eye(len(m))
    resolvents, measures = [], []
    for phase in 2*np.pi*np.arange(64)/64:
        displacement = np.exp(1j*phase)
        resolvents.append(np.linalg.inv((4+displacement)*eye-gram))
        measures.append(displacement/64)
    R = np.stack(resolvents)
    weights = np.array(measures)
    proj = np.einsum("s,sij->ij", weights, R).real
    retained = proj @ m
    norm = np.linalg.norm(retained)
    value = retained/norm
    grad = np.zeros_like(m)
    for index in np.ndindex(m.shape):
        dm = np.zeros_like(m)
        dm[index] = 1
        dgram = dm @ m.T + m @ dm.T
        dproj = np.einsum("s,sij->ij", weights, R @ dgram @ R).real
        direction = dproj @ m + proj @ dm
        dvalue = (direction-value*np.sum(value*direction))/norm
        grad[index] = np.sum(weight*dvalue)
    return value, grad


def gauge_checks():
    def orth(n):
        return np.linalg.qr(RNG.normal(size=(n, n)))[0]
    diagonal = np.vstack((np.diag([2., 2., .5, .5]), np.zeros((1, 4))))
    m = orth(5) @ diagonal @ orth(4).T
    weight = RNG.normal(size=m.shape)
    a, g = local_result(m, weight)
    b, ref = contour_oracle(m, weight)
    u, v = orth(5), orth(4)
    a2, g2 = local_result(u @ m @ v.T, u @ weight @ v.T)
    errors = {"value": max_abs(a-b), "vjp": max_abs(g-ref), "rotated_value": max_abs(a2-u@a@v.T),
              "rotated_vjp": max_abs(g2-u@g@v.T), "norm_error": abs(float(np.linalg.norm(a))-1.)}
    assert max(errors.values()) <= 5e-10
    m0 = np.diag([2., 2., 0., 0.])
    normal = np.zeros_like(m0)
    normal[2, 2] = 1.
    value, grad = local_result(m0, normal)
    expected = 1 / np.linalg.norm(m0)
    wrong, right = expected, float(np.sum(grad*normal))
    # On either sign of this perturbation the normalized leading rank-2 approximation is constant.
    finite = [(local_result(m0+t*normal, normal)[0]*normal).sum().item() for t in (-.01, 0., .01)]
    assert max_abs(value - m0/np.linalg.norm(m0)) < 5.e-11 and abs(right) < 5.e-11
    assert abs(wrong-right) > .3 and max_abs(finite) < 5.e-11
    return {"singular_values_with_left_null": [2,2,.5,.5,0], "rank": 2, "contour_and_frame_errors": errors,
            "normal_direction":{"truncated":right,"exact_normalized_injected_gradient":wrong,
                                "truncated_observable_at_minus_zero_plus":finite,"tangent_guard_rejects_injected":True}}


def boundary_checks():
    pairs = torch.tensor([[0, 1]], dtype=torch.long)
    cot = torch.ones(1, dtype=torch.float64)
    spec = tm.KernelSpec(2, 1, "first_wire_hs")
    records = []
    for delta in [-1e-6, -1e-12, 0., 1e-12, 1e-6]:
        theta = math.pi / 2 + delta
        x = torch.tensor([[theta, 0.], [0., 0.]], dtype=torch.float64)
        forward = tm.pair_values(x, pairs, spec, tm.TruncationSpec(1, "forward_only"))
        assert not forward.values.requires_grad
        try:
            derivative = tm.input_vjp(x, pairs, cot, spec, tm.TruncationSpec(1))[0, 0].item()
            rejected = None
        except tm.UnsupportedTruncationGradient as exc:
            derivative, rejected = None, exc.event
        if abs(delta) < 1e-9:
            assert rejected and rejected["kind"] == "schmidt_cut"
        else:
            assert rejected is None and abs(derivative) < 5e-11
            assert abs(forward.values.item()-float(delta<0)) < 5e-11
        exact = tm.input_vjp(x, pairs, cot, spec, tm.TruncationSpec(2))[0, 0].item()
        assert abs(exact + math.sin(theta)/2) < 5e-12
        records.append({"delta":delta,"truncated":forward.values.item(),"truncated_dt":derivative,
                        "rejection":rejected,"exact_dt":exact})
    spec = tm.KernelSpec(2, 2)
    x = torch.tensor([[0., math.pi/6], [math.pi/4, math.pi/2]], dtype=torch.float64)
    witness = []
    for budget, expected in [(1, 3/16), (2, 3/8)]:
        exe = tm.TruncationSpec(budget)
        k = tm.pair_values(x,pairs,spec,exe).values.item()
        g = tm.input_vjp(x,pairs,cot,spec,exe)[0,0].item()
        assert abs(k-1/8)<5e-12 and abs(g-expected)<5e-12
        witness.append({"budget":budget,"value":k,"derivative":g,"expected":expected})
    return {"bell": records, "same_forward_different_slope":witness}


class Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.factor_inputs = []
        self.largest = 0
        self.largest_shape = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = str(func)
        if any(key in name for key in ("linalg_svd", "linalg_qr")):
            self.factor_inputs.append([name, list(args[0].shape)])
        for item in tree_leaves(result):
            if isinstance(item, torch.Tensor) and item.numel() > self.largest:
                self.largest = item.numel()
                self.largest_shape = list(item.shape)
        return result


def scaling():
    out = []
    for n in (24,48,96):
        spec = tm.KernelSpec(n, 3)
        x = torch.from_numpy(RNG.uniform(-.85,.85,(2,n))).requires_grad_()
        pairs = torch.tensor([[0,1],[1,0],[0,0]])
        cot = x.new_tensor([.75,-.25,-.5])
        trace = Trace()
        with trace:
            k = tm.pair_values(x,pairs,spec,tm.TruncationSpec(2))
            g, = torch.autograd.grad(k.values,x,cot)
        maxfactor = max(math.prod(shape) for _,shape in trace.factor_inputs)
        bonds = k.metadata["actual_internal_bonds"]
        assert torch.isfinite(g).all() and max(bonds)<=2 and trace.largest <= 64*n and maxfactor <= 16
        out.append({"n":n,"repetitions":3,"bond":2,"route":k.metadata["execution_path"],
                    "logical_site_bytes":k.metadata["logical_final_site_bytes"],"max_bond":max(bonds),
                    "visible_largest_numel":trace.largest,"visible_largest_shape":trace.largest_shape,
                    "factorization_operands":sorted(set((key,tuple(shape)) for key,shape in trace.factor_inputs)),
                    "number_factor_calls":len(trace.factor_inputs),"gradient_norm":float(torch.linalg.vector_norm(g)),
                    "values":k.values.detach().tolist()})
    return out


if __name__ == "__main__":
    canonical, raw = map(Path,sys.argv[1:])
    raw.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    record = {"id":"TN-005-R1-20261122","python":sys.version,"torch":torch.__version__,"numpy":np.__version__,
              "code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "clean":not subprocess.check_output(["git","status","--porcelain"],text=True).strip(),
              "start":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),"affinity":psutil.Process().cpu_affinity(),
              "raw":str(raw),"device":"cpu","grid_seed":11323,"mp_threads":torch.get_num_threads(),
              "interop_threads":torch.get_num_interop_threads(),"status":"running"}
    try:
        record["actual_canonical_files"] = check_hashes(canonical)
        record["circuit"] = circuit_checks()
        record["local"] = gauge_checks()
        record["boundary"] = boundary_checks()
        record["width"] = scaling()
        record["status"] = "passed"
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        record.update(end=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start,
                      peak_working_set_bytes=psutil.Process().memory_info().peak_wset)
        (raw/"review-data.json").write_bytes((json.dumps(record,indent=2,allow_nan=False)+"\n").encode())
        print(record["status"],record.get("error",""),raw)
