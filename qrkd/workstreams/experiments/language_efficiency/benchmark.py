"""Bounded, fit-only EFF-LM-01 benchmark using the exact BASE-002 forward/update."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

BASE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
MODEL = "spec002-gpt2-checkpoint-20261122T050508Z"
LANG = "spec002-language-sources-20261122T045645Z"
LEDGER = "proto001-wikitext-articles-v2"
FILES = {
    f"{MODEL}/acquisition.json": (5329, "8191551dfc12762b09dbb6167920b2f503e96e02c01f1df120a9182863556a76"),
    f"{LANG}/manifest.json": (6495, "a28404a9536be2cc4cee6e390dd6e7e0aac74d76a30fc01837f3cfdea21a50d1"),
    f"{LANG}/prepared/wikitext2-train.jsonl": (11087607, "17ee9dd8854558018c2bac967156eac543cf645848fe4a5f45aaadcd77e2796a"),
    f"{LEDGER}/language-manifest.json": (1864, "7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9"),
    f"{LEDGER}/wikitext2.selected.json": (10927, "ac4cfc7608d9cd98597440a09713e040361b0782a6f5c653ec1d361e8afe29bc"),
    f"{LEDGER}/wikitext2.train.jsonl": (4480754, "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"),
    f"{LEDGER}/wikitext2.dev.jsonl": (600663, "013deee580903b18f8360892026a7f64b5bd1a2abf187eaeccdf042697bb58ee"),
}
DESKTOP = "NVIDIA GeForce RTX 4080"
LAPTOP = "NVIDIA GeForce RTX 4070 Laptop GPU"
SEED = 104729
TAPE = "d1aa7aa48c27d5069a8e93afee940cfaf2c6941166e95bd856e8ca57ab910d6e"
INIT = "c37f1f7dcb4958986f47ca58d9ac64b0b05e5b42990a5fbc1ecdfa60563cdd5d"
FIXTURE_PIN = "508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"
FIXTURE_COMMIT = "499ef38726e1a5dcdc48ec95dc27eda24e99893b"
EDGES = ((0, 1), (1, 2), (0, 1), (2, 3))
MODES = ("ordinary_kd", "dense_r1", "trig_r1", "dense_r2", "analytic_r2")
SCALES = {"float64": (1e-11, 1e-11), "float32": (3e-6, 3e-7)}
ENDPOINT_TOL = {"objective": 2e-5, "parameter_witness": 2e-5}
NATIVE_FILES = (
    "scripts/run_comparative_language.py", "scripts/run_language_distillation.py",
    "configs/experiments/base002_registration.json", "configs/experiments/base002_language_execution.json",
    "workstreams/reviewer/proto001/design.json", "src/qrkd/analytic.py", "src/qrkd/mps.py",
    "src/qrkd/dense.py", "src/qrkd/baselines.py", "src/qrkd/comparative_design.py",
    "src/qrkd/comparative_language.py", "src/qrkd/comparative_language_train.py",
    "src/qrkd/comparative_relations.py", "src/qrkd/features.py", "src/qrkd/language_training.py",
    "src/qrkd/training.py", "src/qrkd/numerics.py",
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=30)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temp, path)


def append_event(path, value):
    with path.open("a", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def verify_inputs(args):
    native = args.base_root
    need(git(native, "rev-parse", "HEAD").decode().strip() == BASE and
         not git(native, "status", "--porcelain"), "Use a clean immutable de70cf1 checkout.")
    hashes = {}
    for member in NATIVE_FILES:
        canonical = git(native, "show", f"{BASE}:{member}")
        actual = (native / member).read_bytes().replace(b"\r\n", b"\n")
        need(actual == canonical.replace(b"\r\n", b"\n"), f"Native file differs: {member}")
        hashes[member] = hashlib.sha256(actual).hexdigest()
    for name, (size, expected) in FILES.items():
        path = args.input_root / name
        need(path.stat().st_size == size and sha(path) == expected, f"Seven-file release member differs: {name}")
    fixture = Path(__file__).with_name("fit_hidden.npz")
    need(sha(fixture) == FIXTURE_PIN, "Published M1 fit-only hidden fixture bytes differ.")
    return {"m1_fixture_sha256": FIXTURE_PIN, "m1_fixture_source_commit": FIXTURE_COMMIT,
            "native_sha256_lf": hashes, "input_members": {k: {"size": v[0], "sha256": v[1]} for k,v in FILES.items()},
            "base_commit": BASE, "input_commit": INPUT, "fit_only_modeling": True,
            "development_file_access": "SHA-256 byte verification only; no parsing, scoring or tokenization"}


def nvidia(*fields):
    cmd = ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    lines = subprocess.check_output(cmd, text=True, timeout=20).strip().splitlines()
    return [dict(zip(fields, [v.strip() for v in line.split(",")], strict=True)) for line in lines]


def choose_gpu(policy):
    devices = nvidia("index", "name", "uuid", "pci.bus_id", "driver_version", "memory.total", "compute_cap")
    allowed = {"auto-eligible": (DESKTOP, LAPTOP), "rtx4080": (DESKTOP,), "rtx4070-laptop": (LAPTOP,)}[policy]
    matches = [d for name in allowed for d in devices if d["name"] == name]
    need(matches, f"Requested eligible GPU not detected: {[d['name'] for d in devices]}")
    best = matches[0]
    need(sum(d["name"] == best["name"] for d in matches) == 1, "Select an unambiguous eligible GPU.")
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    if old is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = best["uuid"]
    need(7600 <= int(best["memory.total"]) if best["name"] == LAPTOP else int(best["memory.total"]) >= 15000,
         "Eligible GPU reports an unexpected memory capacity.")
    return {"selected": best, "observed": devices, "visibility_on_entry": old,
            "effective_visibility": os.environ.get("CUDA_VISIBLE_DEVICES")}


def load_native(root):
    sys.path[:0] = [str(root / "scripts"), str(root / "src")]
    import run_comparative_language as base
    from qrkd import analytic, baselines, dense, comparative_relations as relation
    from qrkd import comparative_language_train as native
    modules = [base, analytic, baselines, dense, relation, native]
    need(all(Path(m.__file__).resolve().is_relative_to(root) for m in modules),
         "A dependency was imported from outside the frozen native checkout.")
    return modules


def bind(args, base, gpu):
    torch = base.torch
    if args.cpu_core is None:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        host = {"logical_cpu": None, "affinity": "inherited"}
    else:
        host = base.bind_cpu(args.cpu_core)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if gpu:
        need(torch.cuda.is_available(), "PyTorch cannot reach CUDA.")
        torch.cuda.set_device(0)
        prop = torch.cuda.get_device_properties(0)
        best = gpu["selected"]
        need(prop.name == best["name"] and abs(prop.total_memory / 2**20 - int(best["memory.total"])) < 64,
             "Visible CUDA ordinal zero is not the selected physical device.")
        if getattr(prop, "uuid", None):
            actual = str(prop.uuid).removeprefix("GPU-").lower()
            need(actual == best["uuid"].removeprefix("GPU-").lower(), "CUDA ordinal UUID differs.")
        torch.cuda.set_per_process_memory_fraction(0.9, device=0)
        gpu.update(index_in_process=0, cuda_name=prop.name, properties_vram_bytes=prop.total_memory,
                   compute_capability=[prop.major, prop.minor], sm_count=prop.multi_processor_count)
    return {**host, "gpu": gpu, "platform": platform.platform(), "python": sys.version,
            "torch": str(torch.__version__), "torch_cuda_build": torch.version.cuda,
            "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"),
            "safetensors": importlib.metadata.version("safetensors"),
            "numpy": importlib.metadata.version("numpy"),
            "cuda_initialized": torch.cuda.is_initialized(), "processor": platform.processor(),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "matmul_precision": torch.get_float32_matmul_precision()}


def freeze_batch(args, base):
    reg = base.read_json(args.base_root / "configs/experiments/base002_registration.json")
    design = base.read_json(args.base_root / reg["design_path"])
    args.device = "cuda" if args.mode == "gpu" else "cpu"
    teacher, tokenizer, origin, student_cfg, device = base.model_inputs(
        args, args.input_root / MODEL / "model", args.input_root / LANG, reg)
    train, _, fit = base.load_lane(args.input_root / LEDGER, "train", tokenizer, vocab=student_cfg.vocab_size)
    batches, tape = base.schedule_for(train, reg, SEED)
    need(tape["schedule_sha256"] == TAPE and tape["logical_updates"] == 127,
         "Immutable W2 tape differs.")
    batch = batches[0]
    windows = tape["scheduled_windows"][0]
    need(len(batch) == 4 and sum(w.owned for w in batch) == 319 and max(len(w.ids) for w in batch) == 128,
         "The real representative native B4 first update differs.")
    root_id = reg["study_id"]
    student = base.initialized_student(root_id, SEED, student_cfg, device)
    need(base.model_digest(student) == INIT, "Native seed-104729 initial student digest differs.")
    policy = design["trial_policy"]
    def trial(family, slot, phase="trial"):
        return base.resolve_trial(policy, phase, "development", family, slot, SEED)
    kd, r1, trig = trial("ordinary_kd", 3), trial("dense_fidelity_r1", 0), trial("trig_r1", 0)
    r2 = replace(r1, family="dense_fidelity_r2")
    need((kd.temperature, kd.beta, kd.relation_coefficient, r1.temperature, r1.beta, r1.relation_coefficient,
          r1.scale)==(2, .5, 0, 2, .5, .025, 1) and
         (trig.temperature, trig.beta, trig.relation_coefficient, trig.scale)==(2, .5, .025, 1),
         "Registered objective coefficients differ.")
    trials = dict(zip(MODES, (kd, r1, trig, r2, r2), strict=True))
    return reg, teacher, student, student_cfg, batch, trials, {
        "seed": SEED, "initialization_sha256": INIT, "teacher_tensor_sha256": base.model_digest(teacher),
        "teacher_source": origin, "teacher_dtype": str(next(teacher.parameters()).dtype),
        "student_dtype": str(next(student.parameters()).dtype), "student_config": student_cfg.to_dict(),
        "fit_payload_sha256": fit["payload_sha256"], "scheduled_windows": windows,
        "tape_sha256": TAPE, "owned_targets": 319, "dropout_seed": tape["seeds_epoch_zero"]["dropout"],
        "adamw": base.ADAMW, "trials": {mode: asdict(tr) for mode,tr in trials.items()}
    }


def pair_panels(bundle, base, native):
    torch = base.torch
    import numpy as np
    _, teacher, student, cfg, batch, _, _ = bundle
    student.eval()
    device = next(student.parameters()).device
    with torch.no_grad():
        ids, mask, _ = base.collate(batch, cfg.eos_token_id, device)
        # Native AMP rule for encoders. Detached raw taps are retained at fp32.
        with native._autocast(device):
            hs, ht = native._hidden(student, ids, mask), native._hidden(teacher, ids, mask)
    sr, tr, keys, pairs = [], [], [], []
    for i, w in enumerate(batch):
        anchors = native._eligible_positions(w)
        _, _, semantic = native._banks(hs[i:i+1], ht[i:i+1], w)
        pairs.extend((len(keys)+p, len(keys)+q) for p,q in EDGES if q < len(anchors))
        sr.append(hs[i, list(anchors)].detach().float())
        tr.append(ht[i, list(anchors)].detach().float())
        keys.extend(asdict(k) for k in semantic)
    need(len(keys) == len(pairs) == 16 and tuple(pairs[:4]) == EDGES
         and [k["offset"] for k in keys[:4]] == [1, 42, 85, 126]
         and all(k["document_id"] == "wikitext2:train:row22064" for k in keys[:4]),
         "The published W2 fixture or full-batch anchor roster differs.")
    student_rows, teacher_rows = torch.cat(sr), torch.cat(tr)
    master = torch.tensor(pairs, device=device, dtype=torch.long)
    def panel(name, students, teachers, source):
        n = len(students)
        cot = torch.linspace(-.7, .9, 4, device=device, dtype=torch.float64).repeat(n//4)
        return {"name": name, "student": students, "teacher": teachers, "indices": master[:n],
                "cotangents": cot, "identity": {"tap_origin": source, "keys": keys[:n], "pairs": pairs[:n],
                "cotangents": cot.tolist(), "student_raw_shape": list(students.shape),
                "teacher_raw_shape": list(teachers.shape),
                "student_sha256": hashlib.sha256(students.cpu().contiguous().numpy().tobytes()).hexdigest(),
                "teacher_sha256": hashlib.sha256(teachers.cpu().contiguous().numpy().tobytes()).hexdigest()}}
    with np.load(Path(__file__).with_name("fit_hidden.npz"), allow_pickle=False) as fixture:
        old = [torch.from_numpy(fixture[k]).to(device) for k in ("student", "teacher")]
    need([tuple(x.shape) for x in old] == [(4,384),(4,768)] and
         all(x.dtype == torch.float32 for x in old), "The published fit-only vectors differ in dtype or width.")
    return [panel("published_first_row_4_pairs", *old, "immutable M1 CPU-extracted raw hidden taps"),
            panel("representative_B4_all_rows_16_pairs", student_rows, teacher_rows,
                  "rematerialized raw hidden taps from this host's native model precision")]


def kernel(mode, rows, indices, analytic, baselines, dense):
    if mode == "trig_r1":
        return baselines.kernel_values(rows, indices, baselines.KernelSpec("trig_r1", n_qubits=4))
    r = 1 if mode == "dense_r1" else 2
    backend = analytic if mode == "analytic_r2" else dense
    return backend.pair_values(rows, indices, dense.KernelSpec(4, r, "fidelity")).values


def pooled(raw, relation):
    return relation.prepare_rows(raw.reshape(raw.shape[0], 32, -1).mean(-1), 1)


def value_grad(mode, student, indices, cotangents, modules):
    base, analytic, baselines, dense, relation, _ = modules
    x = student.detach().requires_grad_(True)
    values = kernel(mode, pooled(x, relation), indices, analytic, baselines, dense)
    gradient = base.torch.autograd.grad(values, x, grad_outputs=cotangents)[0]
    return values.detach(), gradient.detach()


@contextmanager
def routed(mode, modules):
    _, analytic, baselines, dense, relation, _ = modules
    original = relation._values
    calls = []
    expected = {"dense_r1": "dense_fidelity_r1", "trig_r1": "trig_r1",
                "dense_r2": "dense_fidelity_r2", "analytic_r2": "dense_fidelity_r2"}
    def handle(rows, pairs, family, calibration, role, losses, qubits):
        need(mode != "ordinary_kd" and expected[mode] == family and qubits == 4,
             "Unexpected backend family or qubit count in native update.")
        calls.append({"role": role, "native_family": family, "actual_backend": mode,
                      "shape": list(rows.shape), "pairs": int(len(pairs))})
        if mode == "analytic_r2":
            return kernel(mode, rows, pairs, analytic, baselines, dense)
        return original(rows, pairs, family, calibration, role, losses, qubits)
    relation._values = handle
    try:
        yield calls
    finally:
        relation._values = original


def parity(panels, bundle, modules):
    base, analytic, baselines, dense, relation, _ = modules
    torch = base.torch
    reg, _, _, _, _, trials, _ = bundle
    rows = []
    for panel in panels:
        pairs = panel["indices"]
        for dtype in (torch.float64, torch.float32):
            dtype_label = str(dtype).split(".")[-1]
            tol_v, tol_g = SCALES[dtype_label]
            student, teacher = panel["student"].to(dtype), panel["teacher"].to(dtype)
            cot = panel["cotangents"].to(dtype)
            values = {}
            for mode in MODES[1:]:
                student_values, signed_gradient = value_grad(mode, student, pairs, cot, modules)
                teacher_values = kernel(mode, pooled(teacher, relation), pairs, analytic, baselines, dense)
                sx, tx = student.detach().requires_grad_(True), teacher.detach().requires_grad_(True)
                with routed(mode, modules) as calls:
                    loss = relation.relation_term(
                        sx.reshape(len(sx), 32, -1).mean(-1), tx.reshape(len(tx), 32, -1).mean(-1),
                        pairs, pairs, trials[mode], {}, reg["losses"], 4) * trials[mode].relation_coefficient
                raw_grad, teacher_grad = torch.autograd.grad(loss, (sx, tx), allow_unused=True)
                need(teacher_grad is None and [c["role"] for c in calls] == ["student", "teacher"],
                     "Teacher detachment or live branch routing failed.")
                values[mode] = (student_values, teacher_values, signed_gradient, loss.detach(), raw_grad)
            for left,right in (("dense_r1","trig_r1"),("dense_r2","analytic_r2")):
                diffs = [float((a-b).abs().max()) for a,b in zip(values[left], values[right], strict=True)]
                need(all(math.isfinite(x) for x in diffs) and
                     max(diffs[0], diffs[1], diffs[3]) <= tol_v and max(diffs[2], diffs[4]) <= tol_g,
                     f"Value/gradient parity failed: {panel['name']}, {dtype}, {left}/{right}, {diffs}")
                need(float(values[left][2].abs().max()) > 0 and float(values[left][4].abs().max()) > 0,
                     "The student VJP or Huber probe was stationary.")
                rows.append({"panel": panel["name"], "dtype": dtype_label, "dense": left, "alternate": right,
                             "max_abs_student_value": diffs[0], "max_abs_teacher_value": diffs[1],
                             "max_abs_signed_raw_student_vjp": diffs[2], "weighted_huber_abs": diffs[3],
                             "max_abs_weighted_huber_raw_student_vjp": diffs[4],
                             "max_dense_raw_signed_gradient": float(values[left][2].abs().max()),
                             "max_dense_raw_weighted_huber_gradient": float(values[left][4].abs().max()),
                             "value_tolerance": tol_v, "raw_gradient_tolerance": tol_g})
    return rows


def measure_cuda(torch, function):
    torch.cuda.synchronize()
    before = {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}
    torch.cuda.reset_peak_memory_stats()
    begin_evt, end_evt = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    begin_evt.record()
    result = function()
    end_evt.record()
    torch.cuda.synchronize()
    end = time.perf_counter()
    after = {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}
    peak = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
    times = {"wall_s": end-start, "gpu_event_ms": begin_evt.elapsed_time(end_evt), "memory_baseline_bytes": before,
             "memory_end_bytes": after, "memory_peak_bytes": peak,
             "memory_peak_delta_bytes": {k: peak[k]-before[k] for k in before}}
    return times, result


def microbenchmark(panels, modules, guard, rows):
    torch = modules[0].torch
    # Warm both sides. Blocks use A/B then B/A at the same device state.
    for panel in panels:
        x, pairs = panel["student"], panel["indices"]
        cot = panel["cotangents"].float()
        def repeat(mode, n):
            for _ in range(n):
                value_grad(mode, x, pairs, cot, modules)
        for left,right in (("dense_r1","trig_r1"),("dense_r2","analytic_r2")):
            for mode in (left,right):
                repeat(mode, 4)
                torch.cuda.synchronize()
            for block in range(6):
                order = (right,left) if block%2 else (left,right)
                for mode in order:
                    guard()
                    times,_ = measure_cuda(torch, lambda: repeat(mode, 16))
                    rows.append({"panel": panel["name"], "mode": mode, "dtype": "float32",
                                 "block": block, "position": order.index(mode), "iterations": 16, **times})


def macrobenchmark(bundle, modules, record, guard, event_file):
    base, _, _, _, _, native = modules
    torch = base.torch
    reg, teacher, cached_student, cfg, batch, trials, tape = bundle
    spec, defs = reg["native_training"]["language"], reg["losses"]
    witnesses = {}
    initial = cached_student.transformer.h[-1].mlp.c_proj.weight.detach().cpu().clone()
    # Reuse a single model allocation, restoring immutable CPU-init bytes for each standalone step.
    initial_state = {k: v.detach().cpu().clone() for k,v in cached_student.state_dict().items()}
    cached_student.train()
    orders = (MODES, MODES, MODES[::-1])
    for rep, order in enumerate(orders):
        for mode in order:
            guard()
            need(record["attempted_optimizer_updates"] < 24, "Disposable optimizer budget exceeded.")
            cached_student.load_state_dict(initial_state)
            torch.manual_seed(tape["dropout_seed"])
            opt = torch.optim.AdamW(cached_student.parameters(), **base.ADAMW)
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            cached_student.zero_grad(set_to_none=True)
            record["attempted_optimizer_updates"] += 1
            append_event(event_file, {"event": "step_start", "mode": mode, "repeat": rep, "utc": utc(),
                                      "attempt": record["attempted_optimizer_updates"]})
            with routed(mode, modules) as calls:
                timed,result = measure_cuda(torch, lambda: native.train_update(
                    teacher, cached_student, opt, scaler, batch, cfg.eos_token_id, spec, defs, trials[mode], {}))
            record["applied_optimizer_updates"] += int(result["optimizer_applied"])
            expected_roles = [] if mode == "ordinary_kd" else ["student", "teacher"]
            step = {"mode": mode, "repeat": rep, "warmup": rep==0, "position": order.index(mode),
                    "initialization_sha256": INIT, "tape_sha256": TAPE, "dropout_seed": tape["dropout_seed"],
                    "route_calls": calls, "result": result, **timed}
            witness_parameter = cached_student.transformer.h[-1].mlp.c_proj.weight
            witness = witness_parameter.detach().cpu() - initial
            step["parameter_witness_max_abs_update"] = float(witness.abs().max())
            step["parameter_witness_grad_l2"] = float(witness_parameter.grad.detach().float().norm())
            record["optimizer_steps"].append(step)
            append_event(event_file, {"event": "step_done", **step, "utc": utc()})
            need([r["role"] for r in calls] == expected_roles and
                 all(r["pairs"] == 4 and r["shape"][1] == 32 for r in calls) and
                 result["valid_targets"] == 319 and result["optimizer_applied"] and
                 step["parameter_witness_max_abs_update"] > 0 and step["parameter_witness_grad_l2"] > 0,
                 "The disposable step failed an applied-update, routing or dose gate.")
            if calls:
                relation_log = result["relation"]
                need([k["offset"] for k in relation_log["keys"]] == [1,42,85,126] and
                     [tuple(p) for p in relation_log["pairs"]] == list(EDGES),
                     "The live native relation roster differs from the frozen fixture.")
            witnesses[mode] = (result["objective"], witness)
            del opt, scaler
        for left,right in (("dense_r1","trig_r1"),("dense_r2","analytic_r2")):
            loss_error = abs(witnesses[left][0]-witnesses[right][0])
            delta_error = float((witnesses[left][1]-witnesses[right][1]).abs().max())
            record["step_parity"].append({"repeat": rep, "dense": left, "alternate": right,
                                          "objective_error": loss_error, "parameter_witness_max_abs_difference": delta_error})
            need(loss_error <= ENDPOINT_TOL["objective"] and delta_error <= ENDPOINT_TOL["parameter_witness"],
                 f"Measured same-kernel step parity failed: {left}/{right}, {loss_error}, {delta_error}")
    need(base.model_digest(teacher) == tape["teacher_tensor_sha256"], "Teacher changed during disposable steps.")


def summarize_timing(record):
    out = {"micro": [], "macro": []}
    for panel in record["panels"]:
        for mode in MODES[1:]:
            cells = [r for r in record["kernel_timings"] if r["panel"] == panel and r["mode"] == mode]
            if cells:
                out["micro"].append({"panel": panel, "mode": mode, "blocks": len(cells),
                    "median_wall_ms_per_call": statistics.median(r["wall_s"]*1000/r["iterations"] for r in cells),
                    "median_event_ms_per_call": statistics.median(r["gpu_event_ms"]/r["iterations"] for r in cells)})
    for mode in MODES:
        cells = [r for r in record["optimizer_steps"] if r["mode"] == mode and not r["warmup"]]
        if cells:
            out["macro"].append({"mode": mode, "repeats": len(cells),
                "median_wall_s": statistics.median(r["wall_s"] for r in cells),
                "median_gpu_event_ms": statistics.median(r["gpu_event_ms"] for r in cells)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-root", type=Path, required=True)
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("cpu-dry","gpu"), required=True)
    p.add_argument("--device-policy", choices=("auto-eligible","rtx4080","rtx4070-laptop"), default="auto-eligible")
    p.add_argument("--execution-id", default="EFF-LM-01-R1")
    p.add_argument("--cpu-core", type=int)
    p.add_argument("--stop-file", type=Path, help="Cooperative stop at the next operation boundary")
    p.add_argument("--wall-minutes", type=float, default=27)
    args = p.parse_args()
    if not 0 < args.wall_minutes <= 28 or (args.mode == "gpu" and args.execution_id != "EFF-LM-01-R1"):
        p.error("GPU execution EFF-LM-01-R1 is bounded at 28 minutes plus external drain.")
    args.base_root, args.input_root, args.output = (path.resolve() for path in (args.base_root,args.input_root,args.output))
    args.output.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    record = {"execution_id": args.execution_id, "mode": args.mode, "started_utc": utc(), "pid": os.getpid(),
              "argv": [sys.executable, *sys.argv], "cwd": str(Path.cwd()), "runner_sha256": sha(Path(__file__)),
              "attempted_optimizer_updates": 0, "applied_optimizer_updates": 0, "physical_shots": 0,
              "new_training_trajectories": 0, "development_scores": 0, "optimizer_steps": [], "step_parity": [],
              "kernel_timings": [], "panels": {}, "timing_setup_s": {},
              "backend_precision": {"micro": "raw and pooled float32; exact backend autograd", "parity": ["float32","float64"],
                                     "gpu_complete_step": "native teacher FP16 and autocast FP16, FP32 student and relation, GradScaler",
                                     "gpu_event_scope": "elapsed CUDA stream interval including gaps between enqueues",
            "timing_memory_scope": "warm caching allocator; use independently reset allocated/reserved peaks"},
              "search_history": {"tested": list(MODES), "existing_r2": "de70cf1:src/qrkd/analytic.py four-parity contraction",
                                 "excluded": ["MPS substitution", "different R1/R2 kernels as a speed comparison",
                                              "TF32", "compilation", "changed tuple tape", "network fetch in runner"]}}
    result = args.output / "result.json"
    events = args.output / "events.jsonl"
    append_event(events, {"event": "run_start", "pid": os.getpid(), "utc": record["started_utc"]})
    def guard():
        if time.perf_counter()-t0 >= args.wall_minutes*60 or (args.stop_file and args.stop_file.exists()):
            raise TimeoutError("Administrative time boundary or stop marker reached.")
    try:
        a = time.perf_counter()
        record["provenance"] = verify_inputs(args)
        gpu = choose_gpu(args.device_policy) if args.mode == "gpu" else None
        record["timing_setup_s"]["source_and_device_preflight"] = time.perf_counter()-a
        guard()
        a = time.perf_counter()
        modules = load_native(args.base_root)
        record["timing_setup_s"]["native_imports"] = time.perf_counter()-a
        base, _, _, _, _, native = modules
        a = time.perf_counter()
        record["runtime"] = bind(args, base, gpu)
        record["timing_setup_s"]["device_activation"] = time.perf_counter()-a
        write_json(args.output/"environment.json", record["runtime"])
        append_event(events, {"event": "device_ready", "utc": utc(), "gpu": gpu, "mode": args.mode})
        guard()
        a = time.perf_counter()
        bundle = freeze_batch(args, base)
        record["batch"] = bundle[-1]
        record["timing_setup_s"]["model_access_tokenization_and_tape"] = time.perf_counter()-a
        a = time.perf_counter()
        panels = pair_panels(bundle, base, native)
        record["panels"] = {panel["name"]: panel["identity"] for panel in panels}
        record["timing_setup_s"]["fit_hidden_extraction"] = time.perf_counter()-a
        guard()
        a = time.perf_counter()
        record["kernel_parity"] = parity(panels, bundle, modules)
        record["timing_setup_s"]["parity_before_time"] = time.perf_counter()-a
        append_event(events, {"event": "parity_pass", "cases": len(record["kernel_parity"]), "utc": utc()})
        if args.mode == "gpu":
            microbenchmark(panels, modules, guard, record["kernel_timings"])
            append_event(events, {"event": "micro_done", "blocks": len(record["kernel_timings"]), "utc": utc()})
            macrobenchmark(bundle, modules, record, guard, events)
        record["status"] = "complete"
        exit_code = 0
    except Exception:
        record.update(status="failed", error=traceback.format_exc())
        exit_code = 1
    record["timing_summary"] = summarize_timing(record)
    record["finished_utc"] = utc()
    record["invocation_wall_s"] = time.perf_counter()-t0
    record["exit_code"] = exit_code
    write_json(result, record)
    append_event(events, {"event": "run_stop", "utc": record["finished_utc"], "status": record["status"],
                          "attempted": record["attempted_optimizer_updates"], "applied": record["applied_optimizer_updates"],
                          "result_sha256": sha(result), "exit_code": exit_code})
    print(json.dumps({"result": str(result), "status": record["status"], "sha256": sha(result),
                      "attempted": record["attempted_optimizer_updates"]}), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

