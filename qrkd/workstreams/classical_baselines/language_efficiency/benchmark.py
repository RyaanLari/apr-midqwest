"""Profile fit-only relation execution, backward and storage on the immutable M1 rows."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter_ns

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np
import psutil
import torch
from torch.profiler import ProfilerActivity, profile
from torch.profiler._memory_profiler import Action

from r1 import prepare_pairs, values, weighted_loss

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import comparative_relations
from qrkd.features import TokenKey, indexed_pairs, pair_features, token_features

M1 = "499ef38"
ORIGINAL = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
M1_DIR = "workstreams/tensor_networks/milestone1"
NAMES = ("native", "cached_bins", "grouped_wire")
BATCHES = 12
CALLS = 96
WEIGHT = 0.025
SCALE = 1.0
DELTA = 1.0
SOURCE = "508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"
NATIVE_FILES = (
    "src/qrkd/baselines.py", "src/qrkd/features.py", "src/qrkd/comparative_relations.py",
)


@dataclass(frozen=True)
class Workload:
    keys: tuple
    pairs: tuple
    student: torch.Tensor
    teacher: torch.Tensor

    def semantic(self):
        return tuple((self.keys[a], self.keys[b]) for a, b in self.pairs)


@dataclass(frozen=True)
class Trial:
    scale: float = SCALE
    family: str = "trig_r1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def blob(commit, path):
    return git("show", f"{commit}:{path}")


def ingest():
    raw = blob(M1, f"{M1_DIR}/fit_hidden.npz")
    receipt = blob(M1, f"{M1_DIR}/evidence.json")
    data = json.loads(receipt)
    assert sha(raw) == data["npz_sha256"] == SOURCE
    assert data["window"]["document_id"] == "wikitext2:train:row22064"
    assert data["pairs"] == [[0, 1], [1, 2], [0, 1], [2, 3]]
    assert [k["offset"] for k in data["keys"]] == [1, 42, 85, 126]
    with np.load(BytesIO(raw), allow_pickle=False) as packet:
        arrays = {}
        for role, width in (("student", 384), ("teacher", 768)):
            a = packet[role]
            assert a.shape == (4, width) and a.dtype == np.float32 and np.isfinite(a).all()
            assert sha(a.tobytes()) == data["hidden_sha256"][role]
            arrays[role] = torch.from_numpy(a.copy())
    fit = Workload(tuple(TokenKey(**k) for k in data["keys"]),
                   tuple(map(tuple, data["pairs"])), arrays["student"], arrays["teacher"])
    return fit, {"packet_commit": git("rev-parse", M1).decode().strip(), "feature_sha256": sha(raw),
                 "feature_receipt_sha256": sha(receipt), "features": data["hidden_sha256"],
                 "window": data["window"], "keys": data["keys"], "pairs": data["pairs"],
                 "student_initial_sha256": data["student_initial_sha256"],
                 "source_kind": "exact authenticated W2 train-only extraction, no inference during benchmark"}


def verify_native():
    records = {}
    for path in NATIVE_FILES:
        historic = blob(ORIGINAL, path)
        working = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        if path.endswith("comparative_relations.py"):
            old = b'losses["calibration_ridge"]'
            repaired = b'losses["feature_match"]["calibration_ridge"]'
            assert historic.count(old) == 1 and historic.replace(old, repaired) == working
        else:
            assert historic == working
        records[path] = {"registered_sha256": sha(historic), "executable_lf_sha256": sha(working)}
    return records


def repeated(fit):
    copies = 64
    keys = tuple(TokenKey(f"SYNTHETIC_COPY_{i}", k.document_id, k.offset, k.token_id)
                 for i in range(copies) for k in fit.keys)
    pairs = tuple((4*i+a, 4*i+b) for i in range(copies) for a, b in fit.pairs)
    return Workload(keys, pairs, fit.student.repeat((copies, 1)), fit.teacher.repeat((copies, 1)))


def bank(raw, keys, role):
    return token_features(raw[None], [keys], layer=role + ".ln_f")


def native_values(raw, keys, indices, role):
    return comparative_relations._values(
        comparative_relations.prepare_rows(bank(raw, keys, role).values, SCALE),
        indices, "trig_r1", {}, role, {"huber_delta": DELTA}, 4,
    )


def native_loss(s, t, keys, pairs):
    sb = bank(s, keys, "student")
    tb = bank(t.detach(), keys, "teacher")
    matched = pair_features(tb, sb, indexed_pairs(sb.keys, pairs))
    return WEIGHT * comparative_relations.relation_term(
        sb.values, tb.values, matched.student_indices, matched.teacher_indices,
        Trial(), {}, {"huber_delta": DELTA}, 4,
    )


def oracle(raw, pairs):
    """Independent explicit per-coordinate grouping and analytic edge derivatives."""
    x = raw.detach().double().numpy()
    n, d = x.shape
    bins = d // 32
    factor = SCALE / (bins * math.sqrt(32))
    wire = np.array([int(j/bins) % 4 for j in range(d)])
    angles = np.array([[math.fsum(row[wire == k]) * factor for k in range(4)] for row in x])
    scores, edges = [], []
    for a, b in pairs:
        dx = angles[a] - angles[b]
        term = np.cos(dx/2)**2
        scores.append(math.prod(term))
        edges.append(np.array([-0.5 * math.sin(dx[q]) * math.prod(term[k] for k in range(4) if k != q)
                               for q in range(4)]))
    def vjp(weights):
        grad = np.zeros((n, 4), dtype=np.float64)
        for index, (a, b) in enumerate(pairs):
            grad[a] += weights[index] * edges[index]
            grad[b] -= weights[index] * edges[index]
        return grad[:, wire] * factor
    return np.asarray(scores), vjp


def prep(data, device):
    return prepare_pairs(data.keys, data.keys, data.semantic(), device)


def make_objective(name, data, plan):
    if name == "native":
        return lambda s, t: native_loss(s, t, data.keys, data.pairs)
    grouping = "bins" if name == "cached_bins" else "wire"
    return lambda s, t: weighted_loss(s, t, plan, grouping=grouping)


def summary(samples):
    q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return {"block_samples": samples, "median": statistics.median(samples),
            "p25": q1, "p75": q3, "min": min(samples), "max": max(samples)}


def parity(data, plan, s, t):
    student_ref, student_vjp = oracle(s, data.pairs)
    teacher_ref, teacher_vjp = oracle(t, data.pairs)
    count = len(data.pairs)
    residual = student_ref - teacher_ref
    clipped = np.clip(residual, -DELTA, DELTA)
    losses = .5 * clipped**2 + DELTA * (abs(residual) - abs(clipped))
    exact_loss = WEIGHT * math.fsum(losses) / count
    exact_grad = student_vjp(WEIGHT * clipped / count)
    signed = np.tile(np.linspace(-.7, .9, 4), count // 4)
    tol, gtol = (3e-6, 3e-7) if s.dtype == torch.float32 else (1e-11, 1e-11)
    result = {}
    for name in NAMES:
        pair_tensor = torch.tensor(data.pairs, dtype=torch.long)
        checks = {}
        for role, raw, cols, vals, vjp in (
            ("student", s, plan.student, student_ref, student_vjp),
            ("teacher_diagnostic", t, plan.teacher, teacher_ref, teacher_vjp),
        ):
            x = raw.detach().requires_grad_(True)
            if name == "native":
                score = native_values(x, data.keys, pair_tensor, role)
            else:
                score = values(x, cols, grouping="bins" if name == "cached_bins" else "wire")
            grad, = torch.autograd.grad(score @ torch.from_numpy(signed).to(score), x)
            check = {"ordered_value_max_abs": float(np.max(abs(score.detach().double().numpy() - vals))),
                     "signed_raw_vjp_max_abs": float(np.max(abs(grad.double().numpy() - vjp(signed))))}
            assert check["ordered_value_max_abs"] <= tol and check["signed_raw_vjp_max_abs"] <= gtol, (name, check)
            assert torch.equal(score[::4], score[2::4]), name
            checks[role] = check
        x, y = (raw.detach().requires_grad_(True) for raw in (s, t))
        loss = make_objective(name, data, plan)(x, y)
        gx, gy = torch.autograd.grad(loss, (x, y), allow_unused=True)
        assert gy is None and torch.count_nonzero(gx) > 0
        error = float(np.max(abs(gx.double().numpy() - exact_grad)))
        assert abs(loss.item() - exact_loss) <= tol and error <= gtol, (name, loss.item(), error)
        result[name] = {**checks, "weighted_huber": loss.item(), "weighted_huber_abs_error": abs(loss.item() - exact_loss),
                        "weighted_raw_student_vjp_max_abs_error": error, "teacher_gradient": False}
    return {"value_atol": tol, "raw_vjp_atol": gtol, "oracle_loss": exact_loss,
            "oracle_student_vjp_max_abs": float(np.max(abs(exact_grad))), "results": result}


def reorder_check(data, plan, s, t):
    reorder = tuple(reversed(range(len(data.keys))))
    t_reorder = t[list(reorder)]
    keys = tuple(data.keys[i] for i in reorder)
    remap = prepare_pairs(data.keys, keys, data.semantic(), s.device)
    result = {}
    for grouping in ("bins", "wire"):
        left = weighted_loss(s, t, plan, grouping=grouping)
        right = weighted_loss(s, t_reorder, remap, grouping=grouping)
        gl, = torch.autograd.grad(left, s)
        gr, = torch.autograd.grad(right, s)
        assert torch.equal(left, right) and torch.equal(gl, gr), grouping
        result[grouping] = True
    return result


def timing(objectives, data, s, t):
    for fn in objectives.values():
        for _ in range(24):
            torch.autograd.grad(fn(s, t), s)
    entries = {name: {stage: [] for stage in ("forward", "backward", "total")} for name in NAMES}
    preparations = []
    for block in range(BATCHES):
        first = perf_counter_ns()
        for _ in range(CALLS):
            prep(data, s.device)
        preparations.append((perf_counter_ns() - first) / CALLS)
        shift = block % len(NAMES)
        order = NAMES[shift:] + NAMES[:shift]
        if (block // len(NAMES)) % 2:
            order = order[::-1]
        for name in order:
            fwd = bwd = 0
            fn = objectives[name]
            for _ in range(CALLS):
                a = perf_counter_ns()
                loss = fn(s, t)
                b = perf_counter_ns()
                torch.autograd.grad(loss, s)
                c = perf_counter_ns()
                fwd += b-a
                bwd += c-b
            entries[name]["forward"].append(fwd / CALLS)
            entries[name]["backward"].append(bwd / CALLS)
            entries[name]["total"].append((fwd+bwd) / CALLS)
    measured = {}
    for name, stages in entries.items():
        total = stages["total"]
        prep_costs = ([0] * BATCHES if name == "native" else preparations)
        measured[name] = {key: summary(payload) for key, payload in stages.items()}
        measured[name]["median_ns_per_occurrence"] = statistics.median(total) / len(data.pairs)
        measured[name]["with_one_plan_per_call"] = summary([x+y for x, y in zip(total, prep_costs)])
        measured[name]["with_one_plan_per_block"] = summary([x+y/CALLS for x, y in zip(total, prep_costs)])
    return {"units": "ns per workload call", "plan_preparation": summary(preparations), "implementations": measured}


def memory(fn, s, t, plan, trace_path):
    """Saved storage snapshots and a separate Torch allocation trace."""
    payload = {}
    input_storages = {raw.untyped_storage().data_ptr() for raw in (s, t)}
    columns = () if plan is None else (*plan.student, *plan.teacher)
    fixed = {idx.untyped_storage().data_ptr(): idx.untyped_storage().nbytes() for idx in columns}
    def store(x):
        storage = x.untyped_storage()
        key = storage.data_ptr()
        if key not in input_storages and key not in fixed:
            payload[key] = storage.nbytes()
        return x
    with torch.autograd.graph.saved_tensors_hooks(store, lambda x: x):
        loss = fn(s, t)
        saved_bytes = sum(payload.values())
        torch.autograd.grad(loss, s)
    del loss
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True) as run:
        loss = fn(s, t)
        grad, = torch.autograd.grad(loss, s)
    run.export_memory_timeline(str(trace_path), device="cpu")
    with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)
    actions = {Action.CREATE.value, Action.DESTROY.value}
    running = peak = 0
    for _, action, bytes_, _ in events:
        if action in actions:
            running += bytes_
            peak = max(running, peak)
    assert peak > 0 and grad.shape == s.shape
    return {"saved_autograd_storage_bytes_excl_input_and_plan": saved_bytes,
            "plan_tensor_storage_bytes": sum(fixed.values()),
            "traced_relative_cpu_allocation_peak_bytes": peak, "traced_net_bytes": running,
            "traced_preexisting_bytes": sum(n for _, a, n, _ in events if a == Action.PREEXISTING.value),
            "trace_events": len(events), "raw_trace": trace_path.name, "raw_trace_sha256": sha(trace_path.read_bytes())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    wall = perf_counter_ns()
    process = psutil.Process()
    process.cpu_affinity([3])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = verify_native()
    fit, identity = ingest()
    results = {}
    for label, data in (("real_fit_four_pairs", fit), ("synthetic_64_copies", repeated(fit))):
        results[label] = {}
        for dtype in (torch.float32, torch.float64):
            name = str(dtype).split(".")[1]
            s = data.student.to(dtype).detach().requires_grad_(True)
            t = data.teacher.to(dtype)
            plan = prep(data, s.device)
            checks = parity(data, plan, s, t)
            if label == "real_fit_four_pairs":
                checks["teacher_semantic_row_reorder_invariant"] = reorder_check(data, plan, s, t)
            objectives = {impl: make_objective(impl, data, plan) for impl in NAMES}
            elapsed = timing(objectives, data, s, t)
            mem = {key: memory(fn, s, t, None if key == "native" else plan,
                               args.output / f"{label}-{name}-{key}.raw.json.gz")
                   for key, fn in objectives.items()}
            results[label][name] = {"role_rows": plan.rows, "ordered_pair_occurrences": plan.occurrences,
                                   "parity": checks, "timing": elapsed, "memory": mem}
    four = results["real_fit_four_pairs"]
    def cost(precision, key):
        return four[precision]["timing"]["implementations"][key]["with_one_plan_per_call"]["median"]
    candidates = [key for key in NAMES[1:] if all(cost(dtype, key) < cost(dtype, "native") for dtype in four)]
    choice = min(candidates, key=lambda key: statistics.geometric_mean(cost(dtype, key) for dtype in four),
                 default=None)
    cpu_name = platform.processor()
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\3") as key:
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    outcome = {
        "source_commit": git("rev-parse", "HEAD").decode().strip(),
        "scoped_git_changes": git("status", "--porcelain", "--", "workstreams/classical_baselines/language_efficiency").decode(),
        "native_commit": ORIGINAL, "native_sources": source, "input": identity, "wall_s": (perf_counter_ns()-wall)/1e9,
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "pid": process.pid, "cpu": cpu_name, "affinity": process.cpu_affinity(),
        "logical_cpu_count": psutil.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False),
        "cpu_seconds": process.cpu_times().user + process.cpu_times().system,
        "versions": {"platform": platform.platform(), "python": sys.version, "executable": sys.executable,
                     "torch": torch.__version__, "numpy": np.__version__, "psutil": psutil.__version__},
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "batch_calls": CALLS, "num_blocks": BATCHES, "warmup_calls": 24,
        "native": "Native token_features + pair_features + trig_r1 + lambda-weighted mean Huber",
        "selected_candidate": choice, "mode": "selected hidden rows, relation-only CPU profile",
        "measurements": results,
    }
    (args.output / "measurements.json").write_text(json.dumps(outcome, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"selected_candidate": choice, "wall_s": outcome["wall_s"]}))


if __name__ == "__main__":
    main()
