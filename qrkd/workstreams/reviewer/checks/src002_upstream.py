"""Fresh third-party graph, value and SGD checks using its exact archived loss."""
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import sys
import types
import warnings

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "QISKIT_NUM_PROCS"):
    os.environ[name] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"

import torch
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(174)
root = Path(sys.argv[1])
source = (root / "artifacts/SRC-001-S1-20261121/S05-losses.py").read_bytes()
sha = hashlib.sha256(source).hexdigest()
assert sha == "3c1b30d53365880976544fbb9fedf90602a93e2b37d318b2ab5f2c8c791f1924"
upstream = types.ModuleType("review_upstream")
exec(compile(source, "upstream_losses.py", "exec"), upstream.__dict__)
D = torch.float64
initial = torch.tensor([[0.14, 0.48, 0.63], [-0.57, 0.34, 0.19], [0.92, -0.27, 0.23]], dtype=D)
teacher = torch.tensor([[-0.75, 0.04], [0.12, 0.79], [0.22, 0.53]], dtype=D, requires_grad=True)
direction = torch.tensor([[0.2, 0.7, -0.1], [0.3, 0.05, 0.1], [-0.1, 0.2, 0.15]], dtype=D)
zero = torch.zeros(3, 2, dtype=D)
weight = 0.7
eta = 0.25


def squared_cos(values, i, j):
    a, b = values[i][:2], values[j][:2]
    return sum(x*y for x, y in zip(a, b)) ** 2 / (sum(x*x for x in a) * sum(y*y for y in b))


def oracle(values):
    s, t = values.tolist(), teacher.detach().tolist()
    return weight * sum((squared_cos(s, i, j) - squared_cos(t, i, j)) ** 2 for i in range(3) for j in range(3)) / 18


def run(backend):
    s = torch.nn.Parameter(initial.clone())
    criterion = upstream.DistillationLoss(kd=0, dr=0, ar=0, qk=weight, qk_backend=backend)
    value = criterion(zero, zero, s, teacher)
    if value.requires_grad:
        value.backward()
    grad = None if s.grad is None else s.grad.detach().clone()
    assert teacher.grad is None
    optimizer = torch.optim.SGD([s], lr=eta)
    optimizer.step()
    delta = float((s.detach() - initial).norm())
    h = 0.002 if backend == "merlin" else 0.00002
    def scalar(z):
        with torch.no_grad():
            return criterion(zero, zero, z, teacher).item()
    fd = (scalar(initial + h * direction) - scalar(initial - h * direction)) / (2 * h)
    observed = {"loss": value.item(), "loss_requires_grad": value.requires_grad,
                "teacher_grad_absent": teacher.grad is None, "student_grad_absent": grad is None,
                "directional_fd": fd, "sgd_delta": delta}
    assert abs(fd) > 1e-5 and value.item() > 0
    if backend == "simple":
        eps = 1e-5
        numerical = torch.zeros_like(initial)
        for i in range(3):
            for j in range(3):
                offset = torch.zeros_like(initial)
                offset[i, j] = eps
                numerical[i, j] = (oracle(initial + offset) - oracle(initial - offset)) / (2 * eps)
        assert abs(oracle(initial) - value.item()) < 1e-12
        assert grad is not None and delta > 0 and torch.equal(grad[:, 2], torch.zeros(3, dtype=D))
        error = float((numerical - grad).abs().max())
        assert error < 1e-8 and abs((grad * direction).sum().item() - fd) < 1e-8
        observed["all_partials_max_error"] = error
    else:
        assert grad is None and delta == 0
        assert value.requires_grad == (backend == "merlin")
    return observed


def verify_retained():
    counts = {}
    for name in ("SRC-002-P1-20261122", "src002-x2-independent-merlin", "src001-merlin-crosscheck-20261121-01"):
        ledger = json.loads((root / "research/evidence/retained" / (name + ".json")).read_bytes())
        for path, spec in ledger["files"].items():
            data = (root / ledger["canonical_directory"] / path).read_bytes()
            assert len(data) == spec["bytes"] and hashlib.sha256(data).hexdigest() == spec["sha256"]
        counts[name] = len(ledger["files"])
    return counts


with warnings.catch_warnings(record=True), threadpool_limits(limits=1):
    findings = {backend: run(backend) for backend in ("simple", "merlin", "qiskit")}
print(json.dumps({"source_sha256": sha, "versions": {p: metadata.version(p) for p in ("torch","numpy","merlinquantum","perceval-quandela","qiskit","qiskit-machine-learning")},
                  "retention": verify_retained(), "observed": findings}, indent=2))
