"""Independent fixed-input gradient probe for the pinned public MerLin QRKD path."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import metadata
import importlib
import json
import math
from pathlib import Path
import platform
import os
import sys
import time
from types import ModuleType

import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import git_info, read_json, sha256, write_json
from qrkd.instrumentation_resources import peak_process_memory

PIN = "f61fb9a3839f219aaee3ec7b63dad9176b5fcfd0"
INDEX = ROOT / "research/evidence/retained/src001-merlin-crosscheck-20261121-01.json"
PROTOCOL = Path(__file__).with_name("protocol.json")
D = torch.float64
ETA = 0.2
X = torch.tensor([[0.8, -0.5], [-0.4, 1.1], [0.6, 0.9], [0.5, 0.1]], dtype=D)
Y = torch.tensor([1, 0, 1, 0])
WS = torch.tensor([[0.44, 0.25], [-0.7, 0.63], [0.3, 0.81]], dtype=D)
WT = torch.tensor([[0.27, -0.68], [0.83, 0.19]], dtype=D)
HEAD = torch.tensor([[0.27, -0.26], [-0.19, 0.4]], dtype=D)
DIRECTION = torch.tensor([[-0.2, 0.3], [0.5, -0.4], [0.7, 0.1]], dtype=D)
DIRECTION = DIRECTION / DIRECTION.norm()


class Tiny(torch.nn.Module):
    def __init__(self, weights: torch.Tensor, *, trainable: bool = True) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weights.clone(), requires_grad=trainable)
        self.calls = 0

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls += 1
        features = batch @ self.weight.T
        return features[:, :2] @ HEAD.T, features


class LeafKernel(torch.nn.Module):
    """Positive-looking output intentionally disconnected from incoming features."""
    input_size = 2

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(features, dim=1)
        gram = (normalized @ normalized.T).square()
        return gram.detach().requires_grad_(torch.is_grad_enabled())


def load_modules(source_store: Path):
    index = read_json(INDEX)
    raw = read_json(source_store / "manifest.json")
    if raw["merlin_commit"] != PIN:
        raise ValueError("Unexpected upstream commit.")
    for relative, expected in index["files"].items():
        path = source_store / relative
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Upstream snapshot mismatch: {relative}")
    # Retain real relative module imports without entering unrelated runtime_lib
    # bootstrap in the original lib/__init__.py.
    namespace = ModuleType("src002_upstream_lib")
    namespace.__path__ = [str(source_store / "merlin/lib")]
    sys.modules[namespace.__name__] = namespace
    losses = importlib.import_module(f"{namespace.__name__}.losses")
    train = importlib.import_module(f"{namespace.__name__}.train")
    return losses, train, len(index["files"])


def cosine_squared_loss(student: list[list[float]], teacher: list[list[float]]) -> float:
    """Independent scalar normalized overlap, then quadratic Huber on [0, 1]."""
    def pair(values, left, right):
        a, b = values[left], values[right]
        dot = math.fsum(x * y for x, y in zip(a, b))
        aa = math.fsum(x * x for x in a)
        bb = math.fsum(y * y for y in b)
        return dot * dot / (aa * bb)

    count = len(student)
    return math.fsum(
        (pair(student, i, j) - pair(teacher, i, j)) ** 2 / 2
        for i in range(count) for j in range(count)
    ) / count**2


def finite_difference(loss, center, step: float) -> float:
    with torch.no_grad():
        plus = float(loss(center + step * DIRECTION))
        minus = float(loss(center - step * DIRECTION))
    return (plus - minus) / (2 * step)


def distillation(losses, backend: str, kd: float = 0, qk: float = 1):
    return losses.DistillationLoss(
        kd=kd, dr=0, ar=0, qk=qk, qk_backend=backend,
        qk_n_modes=3, qk_n_photons=2,
    )


def scalar_record(loss: torch.Tensor, student_weight: torch.Tensor) -> dict:
    optimizer = torch.optim.SGD([student_weight], lr=ETA)
    before = student_weight.detach().clone()
    if loss.requires_grad:
        loss.backward()
    gradient = student_weight.grad
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "loss_requires_grad": loss.requires_grad,
        "student_gradient": None if gradient is None else gradient.tolist(),
        "student_gradient_norm": None if gradient is None else float(gradient.norm()),
        "student_directional_gradient": None if gradient is None else float((gradient * DIRECTION).sum()),
        "student_update_norm": float((student_weight.detach() - before).norm()),
        "student_sgd_equality_error": None if gradient is None else (
            float((student_weight.detach() - (before - ETA * gradient)).abs().max())
        ),
    }


def isolated(losses, backend: str, *, fake: bool = False):
    module = distillation(losses, backend)
    if fake:
        module._merlin_kernel = LeafKernel()
    spl = Tiny(WS)
    teacher = Tiny(WT)
    teacher_logits, teacher_features = teacher(X)

    def evaluate(w):
        features = X @ w.T
        return module(features[:, :2] @ HEAD.T, teacher_logits, features, teacher_features)

    loss = evaluate(spl.weight)
    steps = (1e-5, 3e-6) if backend == "simple" else (0.02, 0.01)
    fd = [finite_difference(evaluate, WS, step) for step in steps]
    result = scalar_record(loss, spl.weight)
    result.update({
        "finite_difference_steps": steps,
        "finite_difference_directional_derivatives": fd,
        "teacher_grad_present": teacher.weight.grad is not None,
        "teacher_weights_equal": torch.equal(teacher.weight.detach(), WT),
    })
    return result, module


def trainer(losses, train, backend: str, *, kd: float, qk: float) -> dict:
    class CountingLoss(losses.DistillationLoss):
        calls = 0

        def forward(self, *args):
            self.calls += 1
            return super().forward(*args)

    weights = CountingLoss(kd=kd, dr=0, ar=0, qk=qk, qk_backend=backend,
                           qk_n_modes=3, qk_n_photons=2)
    student = Tiny(WS)
    teacher = Tiny(WT, trainable=False)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, Y), batch_size=4)
    outcome = train.train_student(
        student, teacher, loader, loader,
        train.TrainConfig(epochs=1, lr=0.01, device="cpu", verbose=False, max_batches=1),
        weights,
    )
    grad = student.weight.grad
    return {
        "teacher_forward_calls": teacher.calls,
        "loss_forward_calls": weights.calls,
        "distillation_loss": outcome["history"]["distill"][0],
        "task_loss": outcome["history"]["task"][0],
        "student_gradient": None if grad is None else grad.tolist(),
        "student_weight": student.weight.detach().tolist(),
        "student_update_norm": float((student.weight.detach() - WS).norm()),
        "teacher_weights_equal": torch.equal(teacher.weight.detach(), WT),
    }


def direct_engine_path(module) -> dict:
    kernel = module._merlin_kernel
    student = Tiny(WS)
    teacher_features = (X @ WT.T).float()
    with torch.no_grad():
        teacher_gram = kernel(teacher_features).detach()

    def live(weight):
        features = (X @ weight.T)[:, :2].float()
        return F.smooth_l1_loss(kernel(features), teacher_gram)

    raw = live(student.weight)
    fd = finite_difference(live, WS, 0.01)
    result = scalar_record(raw, student.weight)
    result["finite_difference_step"] = 0.01
    result["finite_difference_directional_derivative"] = fd
    return result


def check(source_store: Path, result: dict) -> None:
    losses, train, count = load_modules(source_store)
    result["upstream_files_verified"] = count
    classical, _ = isolated(losses, "simple")
    result["live_classical"] = classical
    result["classical_independent_scalar"] = cosine_squared_loss((X @ WS.T)[:, :2].tolist(), (X @ WT.T).tolist())
    assert abs(classical["loss"] - result["classical_independent_scalar"]) <= 1e-12
    assert classical["student_gradient_norm"] > 1e-3
    assert classical["student_update_norm"] > 1e-4 and classical["student_sgd_equality_error"] <= 1e-12
    assert math.isclose(classical["student_directional_gradient"], classical["finite_difference_directional_derivatives"][0],
                        rel_tol=1e-6, abs_tol=1e-8)
    assert classical["student_gradient"][2] == [0, 0]
    assert not classical["teacher_grad_present"] and classical["teacher_weights_equal"]

    leaf, _ = isolated(losses, "merlin", fake=True)
    result["detached_leaf_control"] = leaf
    assert leaf["loss_requires_grad"] and leaf["student_gradient"] is None and leaf["student_update_norm"] == 0
    assert abs(leaf["finite_difference_directional_derivatives"][-1]) > 1e-3

    ce = trainer(losses, train, "simple", kd=0, qk=0)
    qk = trainer(losses, train, "simple", kd=0, qk=1)
    result["trainer_ce"] = ce
    result["trainer_ce_plus_qk_only_config"] = qk
    assert ce == qk
    assert qk["loss_forward_calls"] == qk["teacher_forward_calls"] == 0
    assert qk["distillation_loss"] == 0 and qk["student_update_norm"] > 1e-4 and qk["teacher_weights_equal"]

    merlin, module = isolated(losses, "merlin")
    result["real_merlin_wrapper"] = merlin
    assert merlin["student_gradient"] is None and merlin["student_update_norm"] == 0
    assert merlin["teacher_weights_equal"] and not merlin["teacher_grad_present"]
    assert all(abs(fd) > 1e-4 for fd in merlin["finite_difference_directional_derivatives"])

    kd = trainer(losses, train, "merlin", kd=0.3, qk=0)
    kd_plus_qk = trainer(losses, train, "merlin", kd=0.3, qk=1)
    result["trainer_ce_kd"] = kd
    result["trainer_ce_kd_plus_merlin"] = kd_plus_qk
    assert kd_plus_qk["loss_forward_calls"] == kd_plus_qk["teacher_forward_calls"] == 1
    assert kd_plus_qk["teacher_weights_equal"] and kd["teacher_weights_equal"]
    assert kd_plus_qk["distillation_loss"] > kd["distillation_loss"]
    assert kd_plus_qk["student_gradient"] == kd["student_gradient"]
    assert kd_plus_qk["student_weight"] == kd["student_weight"]

    direct = direct_engine_path(module)
    result["real_merlin_engine_without_wrapper_detach"] = direct
    assert abs(direct["finite_difference_directional_derivative"]) > 1e-4
    if direct["student_gradient"] is None:
        direct["gradient_verdict"] = "no student-weight autograd path"
        assert direct["student_update_norm"] == 0
    else:
        agreement = math.isclose(
            direct["student_directional_gradient"], direct["finite_difference_directional_derivative"],
            rel_tol=3e-2, abs_tol=5e-4,
        )
        direct["gradient_verdict"] = "directional agreement" if agreement else "directional disagreement"
        assert direct["student_sgd_equality_error"] <= 1e-12


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def main() -> int:
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--sources", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(60931)
    start, wall, cpu = now(), time.perf_counter_ns(), time.process_time_ns()
    result = {"direction": DIRECTION.tolist(), "student_shape": list(WS.shape), "teacher_shape": list(WT.shape)}
    error = None
    try:
        with threadpool_limits(limits=1):
            check(args.sources, result)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(error, file=sys.stderr)
        import traceback

        traceback.print_exc()
    metrics = args.output / "metrics.json"
    write_json(metrics, result)
    write_json(args.output / "manifest.json", {
        "run_id": args.output.name, "scope": "Pinned third-party source, fixed synthetic CPU fixtures.",
        "upstream_commit": PIN, "source_store": str(args.sources),
        "source_index_sha256": sha256(INDEX), "code": git_info(ROOT), "script_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(PROTOCOL), "metrics_sha256": sha256(metrics),
        "command_argv": [sys.executable, "-B", "-X", "utf8", *sys.argv],
        "started_at": start, "finished_at": now(), "pid": os.getpid(), "process_cpu_seconds": (time.process_time_ns() - cpu) / 1e9,
        "workload_wall_seconds": (time.perf_counter_ns() - wall) / 1e9, "peak_resident_memory": peak_process_memory(),
        "torch_seed": 60931, "workers": 1, "device": "CPU", "system": platform.platform(), "python": sys.version,
        "versions": {name: metadata.version(name) for name in ("torch", "numpy", "merlinquantum", "perceval-quandela", "threadpoolctl")},
        "exit_code": int(error is not None), "failure": error,
    })
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
