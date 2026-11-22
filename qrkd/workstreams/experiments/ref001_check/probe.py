"""Independent one-step REF-001 check against a scalar analytic four-wire oracle."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import ModuleType

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import git_info, sha256, write_json
from qrkd.instrumentation_resources import peak_process_memory

PINS = {
    "dense": "6fe6274f6b6f7a180c8696e548c94ab18a6a5f3a",
    "features": "83dc34e9f2147e188299ad0fb2aa787216884b8a",
}
IDS = ("A", "B", "C", "D")
INPUTS = ((0.37, -0.7, 1.1), (-0.4, 0.91, -0.31), (0.83, 0.34, -0.62), (-0.6, -0.29, 0.77))
PAIRS = ((0, 1), (2, 0), (0, 1), (1, 0), (2, 3), (1, 1), (3, 0))
COTANGENTS = (0.7, -1.1, 0.25, 1.05, -0.3, 0.5, -0.9)
TEACHER_ORDER = (2, 0, 3, 1)
STUDENT_ORDER = (1, 3, 2, 0)
TEACHER_GROUPS = (1, 3, 0, 2)
STUDENT_GROUPS = (3, 0, 2, 1)
WIRES = 4
WIDTH_S, WIDTH_T = 8, 12
ETA, WEIGHT = 0.15, 1.7


def pinned_module(name: str):
    path = f"src/qrkd/{name}.py"
    commit = PINS[name]
    source = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT, timeout=10)
    module = ModuleType(f"qrkd.{name}")
    module.__file__ = f"{commit}:{path}"
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, {"commit": commit, "path": path, "git_file_sha256": hashlib.sha256(source).hexdigest()}


def values(device, dtype):
    x = torch.tensor(INPUTS, device=device, dtype=dtype)
    ws = torch.tensor([
        [0.47 * math.sin(0.71*j + 0.37*c + 0.2) + 0.19 * math.cos(0.35*j - 0.59*c) for c in range(3)]
        for j in range(WIDTH_S)
    ], device=device, dtype=dtype)
    wt = torch.tensor([
        [0.58 * math.cos(0.39*j + 0.82*c + 0.4) - 0.32 * math.sin(0.57*j - 0.7*c) for c in range(3)]
        for j in range(WIDTH_T)
    ], device=device, dtype=dtype)
    return x, ws, wt


def linear(weights):
    layer = torch.nn.Linear(3, len(weights), bias=False, device=weights.device, dtype=weights.dtype)
    with torch.no_grad():
        layer.weight.copy_(weights)
    return layer


def bank(adapter, layer, x, order, groups, label):
    keys = tuple(adapter.ImageKey(f"synthetic-{name}", "fixed") for name in IDS)
    hidden = layer(x[list(order)]).reshape(len(x), len(layer.weight), 1, 1)
    return adapter.image_features(
        hidden, [keys[index] for index in order],
        [(keys[index],) for index in groups], layer=label, grid_id="single-cell-v1",
    )


def feature_rows(weights, inputs):
    return [[math.fsum(w*v for w, v in zip(row, x)) for row in weights] for x in inputs]


def scalar_pairs(rows, upstream=None):
    gradient = [[0.0] * len(rows[0]) for _ in rows]
    kernel = []
    for p, (i, j) in enumerate(PAIRS):
        delta = [math.fsum(rows[i][k] - rows[j][k] for k in range(q, len(rows[0]), WIRES)) for q in range(WIRES)]
        factors = [math.cos(d / 2)**2 for d in delta]
        kernel.append(math.prod(factors))
        if upstream is not None:
            for k in range(len(rows[0])):
                q = k % WIRES
                part = -0.5 * math.sin(delta[q]) * math.prod(factors[:q] + factors[q+1:])
                contribution = upstream[p] * part
                gradient[i][k] += contribution
                gradient[j][k] -= contribution
    return kernel, gradient


def scalar_relation(weights, inputs, target):
    rows = feature_rows(weights, inputs)
    kernel, _ = scalar_pairs(rows)
    residual = [s-t for s, t in zip(kernel, target)]
    _, feature_gradient = scalar_pairs(rows, [r / len(PAIRS) for r in residual])
    weight_gradient = [
        [math.fsum(g[k] * x[c] for g, x in zip(feature_gradient, inputs)) for c in range(3)]
        for k in range(len(weights))
    ]
    loss = math.fsum(r*r/2 for r in residual) / len(PAIRS)
    return loss, weight_gradient


def max_error(a, b):
    return float((a - torch.as_tensor(b, dtype=a.dtype, device=a.device)).abs().max())


def fixture(dense, adapter, device, dtype, *, run_optimizer):
    x, ws, wt = values(device, dtype)
    teacher = linear(wt)  # Keep as a sentinel: detaching the bank should sever this path.
    target_bank = bank(adapter, teacher, x, TEACHER_ORDER, TEACHER_GROUPS, "teacher.linear")
    canonical = tuple(adapter.GroupKey((adapter.ImageKey(f"synthetic-{name}", "fixed"),)) for name in IDS)
    pairs = adapter.indexed_pairs(canonical, PAIRS)
    spec = dense.KernelSpec(n_qubits=WIRES, repetitions=1, measurement="fidelity")

    def evaluate(layer):
        student_bank = bank(adapter, layer, x, STUDENT_ORDER, STUDENT_GROUPS, "student.linear")
        pair_map = adapter.pair_features(target_bank, student_bank, pairs)
        ks = dense.pair_values(student_bank.values, pair_map.student_indices, spec).values
        kt = dense.pair_values(target_bank.values.detach(), pair_map.teacher_indices, spec).values
        assert ks.requires_grad and not kt.requires_grad and not pair_map.teacher.requires_grad
        return student_bank, pair_map, ks, kt

    student = linear(ws)
    student_bank, pair_map, ks, kt = evaluate(student)
    expected_si = [[STUDENT_GROUPS.index(i), STUDENT_GROUPS.index(j)] for i, j in PAIRS]
    expected_ti = [[TEACHER_GROUPS.index(i), TEACHER_GROUPS.index(j)] for i, j in PAIRS]
    assert pair_map.student_indices.tolist() == expected_si and pair_map.teacher_indices.tolist() == expected_ti
    s_list, t_list, x_list = ws.tolist(), wt.tolist(), x.tolist()
    target, _ = scalar_pairs(feature_rows(t_list, x_list))
    wanted_s, expected_feature_grad = scalar_pairs(feature_rows(s_list, x_list), COTANGENTS)
    cot = torch.tensor(COTANGENTS, device=device, dtype=dtype)
    vjp = dense.input_vjp(student_bank.values, pair_map.student_indices, cot, spec)
    loss = F.smooth_l1_loss(ks, kt)
    grad, = torch.autograd.grad(loss, student.weight)
    true_loss, true_grad = scalar_relation(s_list, x_list, target)
    result = {
        "student_pairs": pair_map.student_indices.tolist(), "teacher_pairs": pair_map.teacher_indices.tolist(),
        "student_kernel": ks.detach().tolist(), "teacher_kernel": kt.tolist(),
        "student_kernel_max_absolute_error": max_error(ks.detach(), wanted_s),
        "teacher_kernel_max_absolute_error": max_error(kt, target),
        "signed_feature_vjp_max_absolute_error": max_error(vjp, [expected_feature_grad[i] for i in STUDENT_GROUPS]),
        "relation_loss": float(loss.detach()), "reference_relation_loss": true_loss,
        "weight_gradient_norm": float(grad.norm()), "weight_gradient_max_absolute_error": max_error(grad, true_grad),
        "teacher_weight_detached_for_loss": teacher.weight.grad is None and torch.equal(teacher.weight.detach(), wt),
    }
    assert result["teacher_weight_detached_for_loss"]
    value_bound, gradient_bound = (3e-13, 2e-11) if dtype == torch.float64 else (3e-6, 6e-6)
    assert max(result["student_kernel_max_absolute_error"], result["teacher_kernel_max_absolute_error"],
               abs(result["relation_loss"] - true_loss)) <= value_bound
    assert max(result["signed_feature_vjp_max_absolute_error"], result["weight_gradient_max_absolute_error"]) <= gradient_bound
    assert result["weight_gradient_norm"] > 0.03
    if not run_optimizer:
        return result

    direction = torch.tensor(
        [[math.cos(0.31 + j * 0.83 - c * 0.47) for c in range(3)] for j in range(WIDTH_S)],
        dtype=dtype, device=device,
    )
    direction = direction / direction.norm()
    step = 2e-6
    fd = (
        scalar_relation((ws + step*direction).tolist(), x_list, target)[0]
        - scalar_relation((ws - step*direction).tolist(), x_list, target)[0]
    ) / (2*step)
    auto = float((grad * direction).sum())
    assert abs(auto-fd) <= 2e-8 and abs(auto) > 1e-4
    result.update({"weight_direction": direction.tolist(), "difference_step": step,
                   "scalar_weight_directional_derivative": fd, "autodiff_weight_directional_derivative": auto})

    def optimizer_step(weight, *, disconnect=False):
        layer = linear(ws)
        optimizer = torch.optim.SGD(layer.parameters(), lr=ETA)
        task = (layer(x).mean(1) - x[:, 0]).square().mean()
        _, _, left, right = evaluate(layer)
        rel = F.smooth_l1_loss(left, right)
        if disconnect:
            rel = rel.detach().requires_grad_(True)
        (task + weight*rel).backward()
        optimizer.step()
        return layer.weight.detach(), rel.requires_grad

    off, _ = optimizer_step(0)
    on, _ = optimizer_step(WEIGHT)
    disconnected, detached_requires_grad = optimizer_step(WEIGHT, disconnect=True)
    delta_error = max_error(on - off, -ETA * WEIGHT * grad)
    result.update({
        "relation_weight": WEIGHT, "sgd_learning_rate": ETA, "relation_update_norm": float((on-off).norm()),
        "on_minus_off_max_absolute_error": delta_error,
        "detached_loss_requires_grad": detached_requires_grad,
        "detached_update_equals_weight_off": torch.equal(disconnected, off),
        "teacher_unchanged_after_all_updates": teacher.weight.grad is None and torch.equal(teacher.weight.detach(), wt),
    })
    assert delta_error <= 2e-12 and result["relation_update_norm"] > 0.003
    assert detached_requires_grad and result["detached_update_equals_weight_off"]
    assert result["teacher_unchanged_after_all_updates"]
    return result


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cuda", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(47171)
    started, before, cpu_start = utc_now(), time.perf_counter_ns(), time.process_time_ns()
    result, sources, error = {}, {}, None
    try:
        dense, sources["dense"] = pinned_module("dense")
        adapter, sources["features"] = pinned_module("features")
        result["cpu_float64"] = fixture(dense, adapter, "cpu", torch.float64, run_optimizer=True)
        if args.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            cuda_start = time.perf_counter_ns()
            result["cuda_float32"] = fixture(dense, adapter, "cuda", torch.float32, run_optimizer=False)
            torch.cuda.synchronize()
            result["cpu_cuda_pair_max_absolute_error"] = max(
                abs(cpu_value - cuda_value)
                for field in ("student_kernel", "teacher_kernel")
                for cpu_value, cuda_value in zip(result["cpu_float64"][field], result["cuda_float32"][field])
            )
            assert result["cpu_cuda_pair_max_absolute_error"] <= 3e-6
            result["cuda_observation"] = {
                "device": torch.cuda.get_device_name(), "torch_cuda": torch.version.cuda,
                "memory_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
                "wall_seconds_synchronized": (time.perf_counter_ns()-cuda_start)/1e9,
            }
    except Exception as exc:
        import traceback

        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    metrics = args.output / "metrics.json"
    write_json(metrics, result)
    write_json(args.output / "manifest.json", {
        "run_id": args.output.name, "task_id": "REF-001", "attempt_id": "X1-integrator",
        "phase": "numerical integration check", "script_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(Path(__file__).with_name("protocol.json")), "code": git_info(ROOT), "sources": sources,
        "metrics_sha256": sha256(metrics), "command_argv": [sys.executable, "-B", "-X", "utf8", *sys.argv],
        "started_at": started, "finished_at": utc_now(), "pid": os.getpid(),
        "cpu_wall_seconds_including_optional_cuda": (time.perf_counter_ns()-before)/1e9,
        "process_cpu_seconds": (time.process_time_ns()-cpu_start)/1e9,
        "peak_resident_memory": peak_process_memory(), "torch": torch.__version__,
        "python": sys.version, "platform": platform.platform(), "torch_cpu_threads": 1,
        "seed": 47171, "cuda_parity_requested": args.cuda, "exit_code": int(error is not None), "error": error,
    })
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
