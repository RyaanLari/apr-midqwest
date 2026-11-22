"""Independent scalar-gate and holomorphic finite-perturbation reference for REF-001."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
REF = "d72150b5e97161c4836ed4989f8338767a7c7d17"
pkg = types.ModuleType("reviewdense")
pkg.__path__ = []
sys.modules[pkg.__name__] = pkg
for name in ("numerics", "dense"):
    module = types.ModuleType("reviewdense." + name)
    sys.modules[module.__name__] = module
    module.__package__ = "reviewdense"
    blob = subprocess.check_output(["git", "show", REF + ":src/qrkd/" + name + ".py"])
    exec(compile(blob, name + ".py", "exec"), module.__dict__)
dense = module
PAIR = [(2, 0), (0, 2), (4, 4), (1, 2), (4, 0), (1, 1), (1, 2)]
CO = np.array([0.35, -0.13, 0.66, 1.2, -1.05, -0.8, -0.31])


def state(x, n, rounds):
    # Here physical qubit 0 is the least significant array bit. Apply every
    # raw-coordinate rotation separately in time and every CNOT explicitly.
    a = np.zeros(2**n, dtype=x.dtype)
    a[0] = 1
    index = np.arange(a.size)
    for _ in range(rounds):
        for j, angle in enumerate(x):
            bit = 1 << (j % n)
            low = index[(index & bit) == 0]
            high = low + bit
            u, v = a[low], a[high]
            c, s = np.cos(angle / 2), np.sin(angle / 2)
            a[low], a[high] = c*u - s*v, s*u + c*v
        for q in range(n - 1):
            lo = index[((index >> q) & 3) == 1]
            hi = lo + (2 << q)
            a[lo], a[hi] = a[hi], a[lo]
    return a


def values(states, obs):
    if obs == "fidelity":
        return np.array([np.dot(states[i], states[j])**2 for i, j in PAIR])
    red = [s.reshape(-1, 2).T @ s.reshape(-1, 2) for s in states]
    return np.array([np.trace(red[i] @ red[j]) for i, j in PAIR])


def check(n, dtype, rounds, obs, rng):
    # The live tensor is deliberately a non-contiguous view. Compare against
    # the actual rounded values passed into the subject in each dtype.
    native = torch.tensor(rng.normal(0, 0.8, (5, 4*n)), dtype=dtype, requires_grad=True)
    x = native[:, ::2]
    base = x.detach().to(torch.float64).numpy()
    states = [state(row, n, rounds) for row in base]
    ref = values(states, obs)
    cot = torch.tensor(CO, dtype=dtype)
    weights = cot.double().numpy()
    grad = np.zeros_like(base)
    for row in (0, 1, 2, 4):
        for col in range(base.shape[1]):
            marked = base[row].astype(complex)
            marked[col] += 1e-25j
            branch = list(states)
            branch[row] = state(marked, n, rounds)
            grad[row, col] = np.dot(values(branch, obs).imag, weights) / 1e-25
    spec = dense.KernelSpec(n, rounds, obs)
    pairs = torch.tensor(PAIR, dtype=torch.long)
    result = dense.pair_values(x, pairs, spec)
    (live,) = torch.autograd.grad(torch.dot(result.values, cot), native)
    with torch.inference_mode():
        isolated = dense.input_vjp(x, pairs, cot, spec)
    assert native.grad is None and torch.equal(live[:, ::2], isolated)
    assert torch.count_nonzero(live[:, 1::2]) == 0 and torch.count_nonzero(isolated[3]) == 0
    assert result.metadata["encoded_distinct_rows"] == 4 and result.metadata["pair_occurrences"] == 7
    assert result.metadata["one_final_state_batch_bytes"] == 4 * 2**n * x.element_size()
    err = np.max(abs(result.values.detach().double().numpy() - ref))
    vjp = np.max(abs(isolated.double().numpy() - grad))
    bound = 3e-6 if dtype is torch.float32 else 3e-13
    assert err <= bound and vjp <= bound
    return float(err), float(vjp), int(base.size)


def empty():
    for rows in (0, 3):
        bank = torch.zeros(rows, 2, dtype=torch.float64, requires_grad=True)
        pairs = torch.empty((0, 2), dtype=torch.long)
        spec = dense.KernelSpec(2, 1, "first_wire_hs")
        result = dense.pair_values(bank, pairs, spec)
        derivative = dense.input_vjp(bank, pairs, torch.empty(0, dtype=bank.dtype), spec)
        assert result.values.numel() == 0 and derivative.shape == bank.shape and torch.count_nonzero(derivative) == 0


rng = np.random.default_rng(914)
summaries = {}
for dtype in (torch.float32, torch.float64):
    rows = [check(n, dtype, r, m, rng) for n in (1, 3, 6, 10)
            for r, m in ((1, "fidelity"), (2, "fidelity"), (1, "first_wire_hs"))]
    summaries[str(dtype)] = {"cases": len(rows), "vjp_components": sum(x[2] for x in rows),
                             "max_value_error": max(x[0] for x in rows), "max_vjp_error": max(x[1] for x in rows)}
empty()
print(json.dumps({"producer": REF, "dense_sha256": hashlib.sha256(blob).hexdigest(), "torch": torch.__version__,
                  "numpy": np.__version__, "seed": 914, "widths": [1,3,6,10], "empty_cases": 2,
                  "results": summaries}, indent=2))
