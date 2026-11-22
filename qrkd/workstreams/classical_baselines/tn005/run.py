"""Frozen TN-005 values, gradients and conditioning checks."""

import argparse
from datetime import datetime, timezone
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
CONFIG_PATH = ROOT / "configs/experiments/tn005_reference.json"
PROTOCOL_PATH = ROOT / "research/protocols/TN-005-v1.md"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
TOL = CONFIG["tolerances"]


def pin_cpu(index):
    if index is None:
        return None
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.c_size_t(1 << index)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, {index})
    return index


def process_peak_bytes():
    if os.name != "nt":
        import resource
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return maxrss if sys.platform == "darwin" else maxrss * 1024

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in
            ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
             "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
             "PagefileUsage", "PeakPagefileUsage")
        ]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32)
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters.PeakWorkingSetSize


def require(condition, description):
    if not condition:
        raise ValueError(description)


def independent_state(coordinates, spec, budget):
    """Small full-register gate loops, with physical cut SVD after each CNOT."""
    n = spec.n_qubits
    angles = [math.fsum(coordinates[wire::n]) for wire in range(n)]
    vector = np.zeros(2**n, dtype=np.float64)
    vector[0] = 1
    for repetition in range(spec.repetitions):
        for wire, angle in enumerate(angles):
            bit = 1 << (n - wire - 1)
            cosine, sine = math.cos(angle / 2), math.sin(angle / 2)
            for index in range(2**n):
                if not index & bit:
                    up, down = vector[index], vector[index | bit]
                    vector[index], vector[index | bit] = cosine * up - sine * down, sine * up + cosine * down
        if spec.measurement == "fidelity" and repetition == spec.repetitions - 1:
            continue
        for cut in range(n - 1):
            control, target = 1 << (n - cut - 1), 1 << (n - cut - 2)
            for index in range(2**n):
                if index & control and not index & target:
                    vector[index], vector[index | target] = vector[index | target], vector[index]
            shape = 2 ** (cut + 1), 2 ** (n - cut - 1)
            if budget is not None and budget < min(shape):
                left, values, right = np.linalg.svd(vector.reshape(shape), full_matrices=False)
                vector = ((left[:, :budget] * values[:budget]) @ right[:budget]).flatten()
                vector /= np.linalg.norm(vector)
    return vector


def independent_values(features, pairs, spec, budget):
    states = [independent_state(row, spec, budget) for row in features]
    if spec.measurement == "fidelity":
        return np.array([float(np.dot(states[a], states[b]))**2 for a, b in pairs])
    densities = [state.reshape(2, -1) @ state.reshape(2, -1).T for state in states]
    return np.array([np.trace(densities[a] @ densities[b]) for a, b in pairs])


def finite_difference(function, base, direction, step):
    return float((function(base + step * direction) - function(base - step * direction)) / (2 * step))


def reference_gradient(function, base, step):
    out = np.empty_like(base)
    direction = np.zeros_like(base)
    for coordinate in np.ndindex(base.shape):
        direction[coordinate] = 1
        out[coordinate] = finite_difference(function, base, direction, step)
        direction[coordinate] = 0
    return out


def difference(a, b):
    return float(np.max(np.abs(a - b)))


def compare_derivative(actual, expected, label):
    require(np.allclose(actual, expected, atol=TOL["directional_absolute"], rtol=TOL["directional_relative"]),
            f"{label} derivative disagrees: max error {difference(actual, expected):.6g}")


def distance_from_exact(approximate, exact):
    n_approx, n_exact = float(np.linalg.norm(approximate)), float(np.linalg.norm(exact))
    cosine = float(np.vdot(approximate, exact) / (n_approx * n_exact)) if n_approx and n_exact else None
    return {"vjp_max_abs_error": difference(approximate, exact),
            "vjp_norm_error": float(np.linalg.norm(approximate - exact)),
            "vjp_cosine": cosine, "vjp_norm": n_approx, "exact_vjp_norm": n_exact}


def execution(bond, mode="spectral_vjp"):
    return backend.TruncationSpec(
        bond, mode, CONFIG["cut_guard_relative_eigenvalue_gap"], CONFIG["qr_guard_relative_min_singular_value"],
    )


def check_grid(entry, runs):
    n = entry["n_qubits"]
    spec = backend.KernelSpec(n, entry["repetitions"], entry["measurement"])
    generator = random.Random(entry["seed"])
    halfwidth = CONFIG["feature_uniform_halfwidth"]
    shape = CONFIG["rows"], CONFIG["grouping_layers"] * n
    base = np.array([[generator.uniform(-halfwidth, halfwidth) for _ in range(shape[1])] for _ in range(shape[0])])
    direction = np.array([[generator.uniform(-1, 1) for _ in range(shape[1])] for _ in range(shape[0])])
    direction /= np.linalg.norm(direction)
    pairs, signed = np.array(CONFIG["pairs"], dtype=np.int64), np.array(CONFIG["cotangents"], dtype=np.float64)
    features = torch.tensor(base, requires_grad=True)
    index, cotangents = torch.tensor(pairs), torch.tensor(signed)
    exact_approx_path = backend.pair_values(features, index, spec, execution(max(entry["bonds"])))
    require(exact_approx_path.metadata["execution_path"] == backend.EXACT_PATH, "Top budget must reach the exact route")
    oracle_exact = independent_values(base, pairs, spec, None)
    reference_exact = lambda current: np.dot(independent_values(current, pairs, spec, None), signed)
    exact_vjp = torch.autograd.grad(exact_approx_path.values, features, grad_outputs=cotangents)[0].detach().numpy()
    step = CONFIG["fd_step"]
    compare_derivative(exact_vjp, reference_gradient(reference_exact, base, step), f"{entry['id']} exact NumPy")
    if spec.repetitions <= 2:
        dense_spec = dense.KernelSpec(n, spec.repetitions, spec.measurement)
        exact_dense = dense.pair_values(features, index, dense_spec)
        exact_dense_vjp = dense.input_vjp(features, index, cotangents, dense_spec).numpy()
        require(difference(exact_dense.values.detach().numpy(), oracle_exact) <= TOL["forward_absolute"],
                "Accepted dense and independent NumPy values disagree")
        require(difference(exact_dense_vjp, exact_vjp) <= TOL["dense_exact_vjp_absolute"],
                "Accepted dense and structural exact VJPs disagree")

    for bond in entry["bonds"]:
        started = time.perf_counter()
        case = {"spec": entry["id"], "bond": bond, "status": "attempted"}
        runs.append(case)
        model = backend.pair_values(features, index, spec, execution(bond))
        live = torch.autograd.grad(model.values, features, grad_outputs=cotangents)[0].detach().numpy()
        public_vjp = backend.input_vjp(features, index, cotangents, spec, execution(bond)).numpy()
        actual = model.values.detach().numpy()
        independent = independent_values(base, pairs, spec, bond)
        reference = lambda current: np.dot(independent_values(current, pairs, spec, bond), signed)
        fd_vjp = reference_gradient(reference, base, step)
        fd_direction = finite_difference(reference, base, direction, step)
        metadata = model.metadata
        cut_events = [
            event for row in metadata["factorization_events"] for event in row["events"]
            if event["kind"] == "schmidt_cut"
        ]
        case.update({
            "features": base.tolist(), "direction": direction.tolist(),
            "values": actual.tolist(), "independent_values": independent.tolist(), "exact_values": oracle_exact.tolist(),
            "live_vjp": live.tolist(), "fd_vjp": fd_vjp.tolist(), "exact_vjp": exact_vjp.tolist(),
            "value_abs_error_vs_approx_fd_oracle": difference(actual, independent),
            "value_abs_error_vs_exact": difference(actual, oracle_exact),
            "vjp_abs_error_vs_approx_fd": difference(live, fd_vjp),
            "directional_vjp": float(np.vdot(live, direction)), "directional_fd": fd_direction,
            "approximation_error": distance_from_exact(live, exact_vjp), "metadata": metadata,
            "relative_cutoff_gap_min": min((item["relative_condition"] for item in cut_events), default=None),
            "elapsed_seconds": time.perf_counter() - started,
        })
        require(difference(actual, independent) <= TOL["forward_absolute"], f"{entry['id']} budget {bond} value oracle")
        compare_derivative(live, fd_vjp, f"{entry['id']} budget {bond} coordinates")
        compare_derivative(np.array(np.vdot(live, direction)), np.array(fd_direction), "Directional finite difference")
        require(difference(live, public_vjp) <= TOL["dense_exact_vjp_absolute"], "Live and public input VJP disagree")
        require(np.linalg.norm(live) > 1e-8 and np.isfinite(live).all(), "Expected a live finite feature gradient")
        require(all(value <= bond for value in metadata["actual_internal_bonds"]), "Stored bonds exceed cap")
        require(max(abs(actual[0] - actual[2]), abs(actual[0] - actual[4])) <= TOL["forward_absolute"], "Pair order failed")
        if spec.measurement == "fidelity":
            require(abs(actual[3] - 1) <= TOL["forward_absolute"], "Fidelity states are not normalized")
        if metadata["execution_path"] != backend.EXACT_PATH:
            require(cut_events and any(item["discarded_relative_weight"] > 1e-12 for item in cut_events),
                    "Expected actual discarded state weight")
        else:
            require(not cut_events and difference(actual, oracle_exact) <= TOL["forward_absolute"],
                    "Exact budget must recover exact kernel")
        case["status"] = "passed"


def analytic_case(record):
    spec = backend.KernelSpec(2, 1, "first_wire_hs")
    pairs = torch.tensor([[0, 1]])
    unit = torch.ones(1, dtype=torch.float64)
    values_at_offsets = {}
    for offset in CONFIG["paired_cutoff_offsets"]:
        value = math.pi / 2 + offset
        features = torch.tensor([[value, 0], [0, 0]], dtype=torch.float64, requires_grad=True)
        diagnostic = backend.pair_values(features, pairs, spec, execution(1, "forward_only"))
        observed = {"forward_only": diagnostic.values[0].item(), "metadata": diagnostic.metadata}
        values_at_offsets[str(offset)] = observed
        require(not diagnostic.values.requires_grad, "Forward-only value unexpectedly carries a gradient")
        if offset == 0:
            try:
                backend.input_vjp(features, pairs, unit, spec, execution(1))
            except backend.UnsupportedTruncationGradient as error:
                observed["unsupported_gradient"] = error.event
            else:
                raise ValueError("Exact Schmidt cutoff tie was not detected")
            exact = backend.input_vjp(features, pairs, unit, spec, execution(2))
            require(abs(exact[0, 0].item() + 0.5) <= TOL["dense_exact_vjp_absolute"], "Exact tie gradient changed")
            observed["exact_input_vjp"] = exact.tolist()
        else:
            output = backend.input_vjp(features, pairs, unit, spec, execution(1))
            expected = np.array(1.0 if offset < 0 else 0.0)
            require(abs(diagnostic.values[0].item() - expected) <= TOL["forward_absolute"], "Wrong Bell cutoff branch")
            direction = np.array([[1.0, 0.0], [0.0, 0.0]])
            oracle = lambda current: independent_values(current, pairs.tolist(), spec, 1)[0]
            step = min(CONFIG["fd_step"], abs(offset) / 5)
            finite = finite_difference(oracle, features.detach().numpy(), direction, step)
            compare_derivative(output[0, 0].item(), finite, f"Bell safe offset {offset}")
            observed.update(input_vjp=output.tolist(), directional_fd=finite, fd_step=step)
    limits = [values_at_offsets[str(offset)]["forward_only"] for offset in (-1e-7, 1e-7)]
    require(abs(limits[0] - limits[1]) >= CONFIG["expected_cutoff_limit_jump_minimum"], "Cutoff jump not detected")
    record["bell_cutoff"] = {"offsets": values_at_offsets, "near_one_sided_values": limits}

    angle = CONFIG["tiny_forward_angle"]
    parameter = torch.tensor(angle, dtype=torch.float64, requires_grad=True)
    def kernel(point, budget):
        row = torch.stack((point, point.new_zeros(())))
        bank = torch.stack((row, torch.zeros_like(row)))
        return backend.pair_values(bank, pairs, spec, execution(budget)).values[0]
    truncated, exact = kernel(parameter, 1), kernel(parameter, 2)
    wrong = truncated.detach() + (exact - exact.detach())
    forward_error = abs(truncated.item() - exact.item())
    require(forward_error < 1e-6, "Near-product forward fixture should be close")
    bad_forward_abs_error = abs(wrong.item() - truncated.item())
    require(bad_forward_abs_error <= CONFIG["bad_forward_absolute_maximum"], "Wrong gradient control changed forward")
    live = torch.autograd.grad(truncated, parameter, retain_graph=True)[0].item()
    bad = torch.autograd.grad(wrong, parameter)[0].item()
    oracle = lambda x: independent_values(np.array([[float(x), 0], [0, 0]]), pairs.tolist(), spec, 1)[0]
    reference = finite_difference(oracle, angle, 1.0, CONFIG["fd_step"])
    compare_derivative(live, reference, "Near-product live derivative")
    require(abs(bad - reference) > CONFIG["bad_vjp_absolute_minimum"], "Wrong derivative control was not detected")

    target, lr, steps = CONFIG["huber_teacher_target"], CONFIG["sgd_learning_rate"], CONFIG["sgd_steps"]
    path = {}
    for budget in (1, 2):
        point = torch.tensor(angle, dtype=torch.float64, requires_grad=True)
        exact_reference = angle
        optimizer = torch.optim.SGD([point], lr=lr)
        trajectory = [angle]
        for _ in range(steps):
            optimizer.zero_grad()
            value = kernel(point, budget)
            torch.nn.functional.huber_loss(value, point.new_tensor(target)).backward()
            optimizer.step()
            if budget == 2:
                value_reference = math.cos(exact_reference / 2)**2
                grad_reference = (value_reference - target) * (-0.5 * math.sin(exact_reference))
                exact_reference -= lr * grad_reference
            require(abs(point.item() - exact_reference) <= TOL["forward_absolute"], "SGD analytic reference disagrees")
            trajectory.append(point.item())
        path[str(budget)] = trajectory
    record["small_forward_bad_vjp"] = {
        "angle": angle, "cutoff_budget": 1, "exact_value": exact.item(), "approx_value": truncated.item(),
        "approximation_value_abs_error": forward_error, "bad_control_value_abs_error": bad_forward_abs_error,
        "live_vjp": live, "wrong_vjp": bad, "independent_approx_fd": reference,
        "bad_vjp_abs_error": abs(bad - reference), "scalar_trajectories": path,
        "first_update_angle_abs_difference": abs(path["1"][1] - path["2"][1]),
    }


def local_factor_cases(record):
    cases = [
        ("equal_retained", np.diag([3.0, 3.0, 2.0, 1.0]), 2, CONFIG["fd_step"]),
        ("equal_discarded_rectangular", np.vstack((np.diag([3.0, 1.0, 1.0]), np.zeros((2, 3)))), 1, CONFIG["fd_step"]),
        ("near_cutoff", np.diag([1.0, 0.9999]), 1, CONFIG["fd_step_matrix_near_gap"]),
    ]
    results = {}
    for label, matrix, rank, step in cases:
        values = np.arange(matrix.size, dtype=np.float64).reshape(matrix.shape)
        direction = np.sin(values + 0.3)
        direction /= np.linalg.norm(direction)
        weight = np.cos(values + 0.7)
        tracked = torch.tensor(matrix, requires_grad=True)
        events = []
        left, center = backend._compress(tracked, execution(rank), {"cut": 0, "repetition": 0}, True, events)
        approximation = (left @ center * torch.tensor(weight)).sum()
        gradient = torch.autograd.grad(approximation, tracked)[0].numpy()
        def independent(current):
            u, s, vh = np.linalg.svd(current, full_matrices=False)
            projected = (u[:, :rank] * s[:rank]) @ vh[:rank]
            return float(np.sum(weight * projected / np.linalg.norm(projected)))
        fd = finite_difference(independent, matrix, direction, step)
        derivative = float(np.vdot(gradient, direction))
        compare_derivative(np.array(derivative), np.array(fd), label)
        require(abs(approximation.item() - independent(matrix)) <= TOL["forward_absolute"], "Matrix value mismatch")
        results[label] = {"shape": list(matrix.shape), "rank": rank, "matrix": matrix.tolist(),
                          "direction": direction.tolist(), "weight": weight.tolist(), "step": step,
                          "vjp": derivative, "finite_difference": fd,
                          "difference": abs(derivative - fd), "events": events}
    record["local_factorizations"] = results
    matrix = torch.tensor([[1.0, 0], [0, 0], [0, 0]], dtype=torch.float64, requires_grad=True)
    try:
        backend._checked_qr(matrix, execution(1), {"kind": "test_qr", "repetition": 0, "cut": 0}, True, [])
    except backend.UnsupportedTruncationGradient as error:
        record["qr_rank_deficient_guard"] = error.event
    else:
        raise ValueError("Rank-deficient QR must reject a live VJP")


def identity(path):
    return {"sha256": sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-index", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "run_id": args.output.name, "task_id": CONFIG["task_id"], "attempt_id": CONFIG["attempt_id"],
        "protocol_id": CONFIG["protocol_id"], "questions": CONFIG["questions"],
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_state": subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() or None,
        "inputs": {str(path.relative_to(ROOT)).replace("\\", "/"): identity(path) for path in (CONFIG_PATH, PROTOCOL_PATH)},
        "command": sys.orig_argv, "started_at": datetime.now(timezone.utc).isoformat(),
        "process_id": os.getpid(), "status": "failed", "grid": [],
    }
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        pinned = pin_cpu(args.cpu_index)
        global torch, np, backend, dense
        import numpy as np
        import torch
        from qrkd import dense, truncated_mps as backend
        torch.set_num_threads(CONFIG["cpu_threads"])
        torch.set_num_interop_threads(1)
        result["environment"] = {
            "python": sys.version, "interpreter": sys.executable, "numpy": np.__version__,
            "torch": torch.__version__, "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
            "os": platform.platform(), "numerical_intraop_threads": torch.get_num_threads(),
            "numerical_interop_threads": torch.get_num_interop_threads(), "pinned_logical_cpu": pinned,
        }
        for spec in CONFIG["specs"]:
            check_grid(spec, result["grid"])
        analytic_case(result)
        local_factor_cases(result)
        result["status"] = "passed"
    except Exception as error:
        result["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(wall_seconds=time.perf_counter() - wall, process_cpu_seconds=time.process_time() - cpu,
                      finished_at=datetime.now(timezone.utc).isoformat(), peak_process_rss_bytes=process_peak_bytes())
        path = args.output / "metrics.json"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    for case in result["grid"]:
        print(case["spec"], case["bond"], "value-versus-exact", case["value_abs_error_vs_exact"],
              "gradient-versus-FD", case["vjp_abs_error_vs_approx_fd"])
    print("Passed", len(result["grid"]), "bond/circuit cases, plus conditioning and wrong-gradient controls")


if __name__ == "__main__":
    main()
