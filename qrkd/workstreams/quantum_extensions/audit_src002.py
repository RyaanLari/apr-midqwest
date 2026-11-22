"""Focused audit of the unchanged third-party loss. Run from a campaign checkout."""
import argparse
import ast
import datetime as dt
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Bound native worker pools before scientific imports occur.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "QISKIT_NUM_PROCS"):
    os.environ[variable] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F


ROLE = Path("workstreams/quantum_extensions")
PROTOCOL = Path("research/protocols/SRC-002-P1.json")
CONFIG = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
FIX = CONFIG["fixture"]
SRC = Path(CONFIG["source"]["path"]).parent
DTYPE = torch.float64


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_loss():
    path = SRC / "losses.py"
    if sha(path) != CONFIG["source"]["sha256"]:
        raise ValueError("Pinned losses.py SHA-256 mismatch")
    spec = importlib.util.spec_from_file_location("pinned_qrkd_losses", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_selectors():
    tree = ast.parse((SRC / "runner.py").read_bytes())
    assignment = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                      and t.id == "variants" for t in node.targets))
    return {k.value: {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
            for k, call in zip(assignment.value.keys, assignment.value.values)}


class Fixture:
    def __init__(self, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        g = torch.Generator().manual_seed(seed)

        def rand(*shape):
            return torch.randn(shape, generator=g, dtype=DTYPE)

        b, d, s, t = (FIX[k] for k in ("batch_size", "input_dim", "student_width", "teacher_width"))
        self.x = rand(b, d)
        self.w = rand(d, s) / d**0.5
        self.teacher_w = torch.nn.Parameter(rand(d, t) / d**0.5, requires_grad=False)
        self.teacher = self.features(self.teacher_w)
        self.head = rand(s, FIX["num_classes"])
        self.teacher_logits = self.teacher @ rand(t, FIX["num_classes"])
        self.labels = torch.arange(b) % FIX["num_classes"]
        directions = [rand(d, s) for _ in range(FIX["directions"])]
        self.directions = [v / v.norm() for v in directions]

    def features(self, w):
        return F.softplus(self.x @ w)


def simple_reference(s, t):
    """All ordered pairs, Huber at beta 1, analytic derivative from both occurrences."""
    width = min(s.shape[1], t.shape[1])
    s, t = s[:, :width], t[:, :width]
    norm_s = np.linalg.norm(s, axis=1)
    a = s / norm_s[:, None]
    b = t / np.linalg.norm(t, axis=1)[:, None]
    total = 0.0
    grad = np.zeros_like(s)
    n = len(s)
    for i in range(n):
        for j in range(n):
            c = np.dot(a[i], a[j])
            r = c**2 - np.dot(b[i], b[j])**2
            total += (0.5 * r**2 if abs(r) <= 1 else abs(r) - 0.5) / n**2
            coeff = 2 * c * np.clip(r, -1, 1) / n**2
            grad[i] += coeff * (a[j] - c * a[i]) / norm_s[i]
            grad[j] += coeff * (a[i] - c * a[j]) / norm_s[j]
    return float(total), grad


def norm(grad):
    return None if grad is None else grad.norm().item()


def isolated(model, fixture, student, teacher):
    return model(student @ fixture.head, fixture.teacher_logits, student, teacher)


class BoundaryProbe:
    """Differentiable torch / NumPy RBF witnesses at the original engine call boundary."""
    def __init__(self, width):
        self.input_size = width
        self.calls = []

    def __call__(self, x):
        self.calls.append({"kind": "torch", "dtype": str(x.dtype),
                           "shape": list(x.shape), "requires_grad": x.requires_grad,
                           "grad_mode": torch.is_grad_enabled()})
        return torch.exp(-((x[:, None] - x[None, :])**2).sum(-1))

    def evaluate(self, x, y):
        self.calls.append({"kind": "numpy", "dtype": str(x.dtype),
                           "shape": list(x.shape), "self_kernel": x is y})
        return np.exp(-((x[:, None] - y[None, :])**2).sum(-1))


def configure_probe(model, backend):
    probe = BoundaryProbe(FIX["student_width"])
    if backend == "merlin":
        model._merlin_kernel = probe
    elif backend == "qiskit":
        model._qiskit_kernel = probe
        model._qiskit_dim = FIX["student_width"]
    return probe


def paired_step(model, fixture, q_weight):
    model.qk = q_weight
    model.kd, model.kd_alpha = 0.5, 0.5
    model.dr, model.ar = 0.1, 0.1
    w = torch.nn.Parameter(fixture.w.clone())
    optimizer = torch.optim.SGD([w], lr=FIX["learning_rate"])
    s = fixture.features(w)
    logits = s @ fixture.head
    loss = F.cross_entropy(logits, fixture.labels) + model(
        logits, fixture.teacher_logits, s, fixture.teacher)
    loss.backward()
    gradient = w.grad.detach().clone()
    optimizer.step()
    return loss.item(), gradient, w.detach()


def evaluate(module, seed, backend, instrumented=False):
    fixture = Fixture(seed)
    model = module.DistillationLoss(kd=0, dr=0, ar=0, qk=1, qk_backend=backend)
    probe = configure_probe(model, backend) if instrumented else None
    w = torch.nn.Parameter(fixture.w.clone())
    student = fixture.features(w)
    teacher_leaf = fixture.teacher.clone().requires_grad_()
    q = isolated(model, fixture, student, teacher_leaf)
    first = None if probe is None else probe.calls.copy()
    gs, gw, gt = (torch.autograd.grad(q, (student, w, teacher_leaf), allow_unused=True)
                  if q.requires_grad else (None, None, None))
    step = FIX["finite_difference_steps"][backend]
    directions = []
    for v in fixture.directions:
        with torch.no_grad():
            plus = isolated(model, fixture, fixture.features(w + step*v), fixture.teacher)
            minus = isolated(model, fixture, fixture.features(w - step*v), fixture.teacher)
        fd = (plus.item() - minus.item()) / (2 * step)
        directions.append({"fd": fd, "autograd": None if gw is None else (gw*v).sum().item()})

    tail_change = teacher_leaf.detach().clone()
    tail_change[:, FIX["student_width"]:] += 10
    tail_error = abs(isolated(model, fixture, student, tail_change).item() - q.item())
    original_teacher = fixture.teacher_w.clone()
    base, base_g, base_w = paired_step(model, fixture, 0.0)
    full, full_g, full_w = paired_step(model, fixture, FIX["quantum_coefficient"])
    row = {"seed": seed, "backend": backend, "execution": "boundary_probe" if probe else "real",
           "isolated_loss": q.item(), "isolated_requires_grad": q.requires_grad,
           "student_feature_grad_norm": norm(gs), "student_weight_grad_norm": norm(gw),
           "teacher_sentinel_grad_norm": norm(gt), "directions": directions,
           "width_tail_error": tail_error, "base_loss": base, "full_loss": full,
           "loss_increment": full-base, "base_gradient_norm": norm(base_g),
           "gradient_delta_norm": norm(full_g-base_g), "update_delta_norm": norm(full_w-base_w),
           "base_update_norm": norm(base_w-fixture.w), "initial_boundary_calls": first,
           "frozen_teacher_unchanged": torch.equal(original_teacher, fixture.teacher_w),
           "frozen_teacher_grad_none": fixture.teacher_w.grad is None}
    if backend == "simple":
        val, grad = simple_reference(student.detach().numpy(), fixture.teacher.numpy())
        row["reference_value_error"] = abs(val-q.item())
        row["reference_feature_grad_max_error"] = np.abs(grad-gs.numpy()).max().item()
    if not instrumented and backend in ("merlin", "qiskit"):
        engine = getattr(model, f"_{backend}_kernel")
        row["engine_class"] = type(engine).__module__ + "." + type(engine).__qualname__
        if backend == "qiskit":
            row["qiskit_reps"] = engine.feature_map.reps
            row["qiskit_entanglement"] = engine.feature_map.entanglement
            sampler = engine.fidelity._sampler
            row["sampler"] = type(sampler).__qualname__
            row["sampler_options"] = str(sampler.options)
    return row


def controls(module, seed):
    f = Fixture(seed)
    t, s = f.teacher.clone(), f.features(f.w)
    args = s @ f.head, f.teacher_logits, s, t
    def loss(name):
        return module.DistillationLoss(kd=0, dr=0, ar=0, qk=1, qk_backend=name)

    simple = loss("simple")
    miss = loss("unrecognized")
    debug_rejected = False
    try:
        module.fidelity_kernel_matrix(s, backend="unrecognized")
    except ValueError:
        debug_rejected = True
    # A wider student makes the discarded student's gradient directly observable.
    wide = torch.cat([s, t[:, :2]], dim=1).detach().requires_grad_()
    rev = simple(args[0], args[1], wide, t[:, :4])
    grad, = torch.autograd.grad(rev, wide)
    # Capture the literal KD multiplication independent of the PyTorch KL helper.
    logits, target = args[:2]
    log_s = torch.log_softmax(logits/4, dim=1)
    log_t = torch.log_softmax(target/4, dim=1)
    ref_kd = (log_t.exp() * (log_t - log_s)).sum(dim=1).mean() * 4**2 * .25
    actual_kd = module.DistillationLoss(kd=.5, kd_alpha=.5, dr=0, ar=0, qk=0)(*args)
    return {"seed":seed, "unknown_selector_error_vs_simple": abs(miss(*args).item()-simple(*args).item()),
            "debug_helper_rejects_unknown":debug_rejected, "wider_student_value_error":abs(rev.item()-simple(*args).item()),
            "wider_student_discarded_grad_norm":norm(grad[:, 4:]), "wider_student_retained_grad_norm":norm(grad[:, :4]),
            "kd_effective_coefficient":.25, "kd_value_error":abs(actual_kd.item()-ref_kd.item())}


def check_row(r):
    live = r["backend"] == "simple"
    ends = [abs(v["fd"]) for v in r["directions"]]
    checks = {"perturbed_forward_nonstationary": max(ends)>1e-7, "positive_isolated_loss":r["isolated_loss"]>0,
              "teacher_target_detached":r["teacher_sentinel_grad_norm"] is None,
              "frozen_teacher":r["frozen_teacher_unchanged"] and r["frozen_teacher_grad_none"],
              "correct_width":r["width_tail_error"]<=1e-12,
              "base_update_live":r["base_update_norm"]>0}
    if live:
        checks.update(reference_value=r["reference_value_error"]<1e-12,
                      reference_input_gradient=r["reference_feature_grad_max_error"]<1e-10,
                      directions=all(abs(v["fd"]-v["autograd"])<1e-7 for v in r["directions"]),
                      live_weight=r["student_weight_grad_norm"]>0,
                      changed_update=r["update_delta_norm"]>1e-12)
    else:
        checks.update(student_input_disconnected=r["student_feature_grad_norm"] is None,
                      student_weight_disconnected=r["student_weight_grad_norm"] is None,
                      same_update=r["gradient_delta_norm"]==r["update_delta_norm"]==0)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_output_dir", type=Path)
    out = parser.parse_args().new_output_dir
    out.mkdir(parents=True, exist_ok=False)
    warnings_path = out/"warnings.txt"
    import warnings
    warnings.simplefilter("once")
    with warnings_path.open("w", encoding="utf-8") as log:
        warnings.showwarning = lambda message, cat, filename, lineno, *args, **kw: print(
            f"{cat.__name__}: {message} ({filename}:{lineno})", file=log)
        run(out)


def run(out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    begin = dt.datetime.now(dt.timezone.utc)
    cpu_start = time.process_time()
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    dirty = subprocess.check_output(["git","status","--porcelain"],text=True).strip()
    module = load_loss()
    data = {"rows": [], "controls": [], "real_engine_failures": [], "checks": [],
            "runner_selectors_static": upstream_selectors()}
    for seed in FIX["seeds"]:
        data["controls"].append(controls(module, seed))
        for backend in ("simple", "merlin", "qiskit"):
            try:
                row = evaluate(module, seed, backend)
                data["rows"].append(row)
            except Exception as exc:
                if backend == "simple":
                    raise
                data["real_engine_failures"].append({"seed":seed, "backend":backend,
                    "error":repr(exc), "traceback":traceback.format_exc()})
            if backend != "simple":
                data["rows"].append(evaluate(module, seed, backend, instrumented=True))
    for row in data["rows"]:
        data["checks"].append({"seed":row["seed"], "backend":row["backend"],
                               "execution":row["execution"], "assertions":check_row(row)})
    control_ok = all(c["debug_helper_rejects_unknown"] and c["unknown_selector_error_vs_simple"]==0
                     and c["wider_student_value_error"]<1e-12 and c["wider_student_discarded_grad_norm"]==0
                     and c["wider_student_retained_grad_norm"]>0 and c["kd_value_error"]<1e-12 for c in data["controls"])
    ok = control_ok and all(all(c["assertions"].values()) for c in data["checks"])
    data["all_supported_checks_pass"] = bool(ok)
    save(out/"measurements.json", data)
    packages = sorted({(d.metadata["Name"],d.version) for d in md.distributions() if d.metadata["Name"]})
    save(out/"packages.json", packages)
    end = dt.datetime.now(dt.timezone.utc)
    save(out/"run.json", {"run_id":out.name,"task":"SRC-002","protocol":"SRC-002-P1","commit":commit,
         "dirty":dirty,"config_sha256":sha(PROTOCOL),"source_sha256":sha(SRC/"losses.py"),
         "script_sha256":sha(Path(__file__)),"source_runner_sha256":sha(SRC/"runner.py"),
         "source_defaults_sha256":sha(SRC.parent/"configs/defaults.json"),"executable":sys.executable,
         "python":sys.version,"platform":platform.platform(),"processor":platform.processor(),
         "pid":os.getpid(),"start_utc":begin.isoformat(),"end_utc":end.isoformat(),
         "wall_seconds":(end-begin).total_seconds(),"process_cpu_seconds":time.process_time()-cpu_start,
         "peak_memory":"unmeasured","threads":torch.get_num_threads(),"device":"cpu","torch":torch.__version__,
         "numpy":np.__version__,"argv":sys.argv,"exit_code":0 if ok else 1,
         "measurements_sha256":sha(out/"measurements.json"),"evidence":"focused numerical check"})
    print(len(data["rows"]), "rows;", len(data["real_engine_failures"]), "real-engine errors; pass =", ok)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
