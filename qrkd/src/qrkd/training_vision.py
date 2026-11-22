"""Controlled vision training, one-step controls and complete run receipts."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import traceback

import torch
from torch.nn import functional as F

from . import baselines, dense
from .cli import git_info, read_json, sha256, write_json
from .instrumentation_resources import peak_process_memory
from .training import (
    BatchOrder, Relations, draw_relations, freeze_teacher, model_digest, restore_rng, rng_state, vision_terms,
)
from .training_io import ROOT, atomic_save, json_hash, load_vision, read_checkpoint, split_ids
from .vision_models import build_vision_model


SOURCE_FILES = (
    "src/qrkd/dense.py", "src/qrkd/baselines.py", "src/qrkd/features.py", "src/qrkd/language_eval.py",
    "src/qrkd/vision_models.py", "src/qrkd/training.py", "src/qrkd/training_io.py",
    "src/qrkd/training_vision.py", "scripts/run_distillation.py",
)
PROTOCOL = "research/protocols/TRAIN-001-v1.json"
ENVIRONMENT_LOCK = "configs/environment/windows-cu118.lock.txt"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_global(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def architecture(model):
    return {"id": model.architecture_id, "layer": model.feature_layer, "feature_shape": model.feature_shape,
            "input_shape": model.input_shape, "grid_id": model.grid_id,
            "parameters": sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def vision_eval(model, dataset, ids, batch_size, device):
    """Fixed development partition, summed classification NLL and exact count."""
    model.eval()
    total = 0.0
    correct = 0
    dtype = next(model.parameters()).dtype
    for start in range(0, len(ids), batch_size):
        x, y = dataset.batch(ids[start:start+batch_size], device, dtype)
        logits = model(x)
        total += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(1) == y).sum())
    return {"source": "reserved development subset of official train", "examples": len(ids),
            "correct": correct, "accuracy": correct / len(ids), "total_nll": total, "mean_nll": total / len(ids)}


def take_step(model, optimizer, objective):
    if objective.ndim or not bool(torch.isfinite(objective)):
        raise ValueError("Objective must be a finite scalar.")
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    for parameter in model.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise ValueError("Training produced a nonfinite gradient.")
    optimizer.step()


def prepare_teacher(args, config, data, split, device, out, identity):
    seed_global(config["seeds"]["teacher"])
    teacher = build_vision_model(config["dataset"], "teacher").to(device)
    before = model_digest(teacher)
    candidate = args.teacher_checkpoint
    if args.resume is not None and candidate is None:
        candidate = args.resume.parent / "teacher.pt"
    path = out / "teacher.pt"
    if candidate is None:
        initial_order = BatchOrder(split["train"], config["batch_size"], config["seeds"]["teacher_order"])
        optimizer = torch.optim.Adam(teacher.parameters(), lr=config["teacher_lr"], foreach=False)
        teacher.train()
        for step in range(1, config["teacher_steps"] + 1):
            ids = initial_order.next()
            x, y = data.batch(ids, device, torch.float32)
            loss = baselines.task_cross_entropy(teacher(x), y)
            take_step(teacher, optimizer, loss)
            append(out / "teacher_train.jsonl", {"step": step, "ids": ids, "task": float(loss.detach())})
        after = model_digest(teacher)
        if before == after:
            raise ValueError("Warm teacher did not change under supervised updates.")
        record = {
            "schema_version": 1, "role": "teacher", "dataset_contract": identity,
            "architecture": architecture(teacher), "state": teacher.state_dict(), "fingerprint": after,
            "initial_fingerprint": before, "steps": config["teacher_steps"], "seed": config["seeds"]["teacher"],
            "dev": vision_eval(teacher, data, split["dev"], config["batch_size"], device),
        }
        atomic_save(path, record)
    else:
        record = read_checkpoint(candidate)
        if (record["role"], record["architecture"], record["dataset_contract"]) != (
            "teacher", architecture(teacher), identity
        ):
            raise ValueError("Input teacher does not match the model and train-only split contract.")
        teacher.load_state_dict(record["state"])
        if record["fingerprint"] != model_digest(teacher):
            raise ValueError("Teacher checkpoint fingerprint mismatch.")
        shutil.copyfile(candidate, path)
    freeze_teacher(teacher)
    return teacher, {"path": path.name, "sha256": sha256(path), "fingerprint": record["fingerprint"],
                     "initial_fingerprint": record["initial_fingerprint"], "trained_steps": record["steps"],
                     "source_checkpoint": str(candidate) if candidate else None,
                     "architecture": architecture(teacher), "dev": record["dev"]}


def flatten(parameters):
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


def verify_updates(config, student, teacher, data, split, options):
    """On/off SGD controls on the same real image batch and parameter state."""
    device = torch.device("cpu")
    s0 = deepcopy(student).to(device=device, dtype=torch.float64).eval()
    t = deepcopy(teacher).to(device=device, dtype=torch.float64).requires_grad_(False).eval()
    teacher_before = model_digest(t)
    size = config["batch_size"]
    ids = tuple(split["train"][:size])
    x, y = data.batch(ids, device, torch.float64)
    draw = draw_relations(size, options, random.Random(config["seeds"]["controls"]))
    cases = (
        ("task", "task", 0.41, options),
        ("output_kd", "output_kd", 0.37, options),
        ("rkd_distance", "rkd_distance", 0.29, options),
        ("rkd_angle", "rkd_angle", 0.31, options),
        ("fidelity_r1", "relation", 0.23, replace(options, kernel=dense.KernelSpec(4, 1, "fidelity"))),
        ("fidelity_r2", "relation", 0.23, replace(options, kernel=dense.KernelSpec(4, 2, "fidelity"))),
        ("projected_r1", "relation", 0.23, replace(options, kernel=dense.KernelSpec(4, 1, "first_wire_hs"))),
    )
    lr = 0.07

    def term(model, name, registered_options):
        _, values, _ = vision_terms(
            model, t, x, y, ids, dataset=config["dataset"], grid_id=s0.grid_id,
            options=registered_options, draw=draw, coefficients={name: 1},
        )
        return values[name]

    def stepped(name, registered_options, coefficient, *, disconnect=False):
        model = deepcopy(s0)
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        background = 0.02 * sum(p.square().sum() for p in model.parameters())
        if coefficient:
            loss = term(model, name, registered_options)
            if disconnect:
                loss = loss.detach().requires_grad_(True)
            background = background + baselines.combine_losses({name: loss}, {name: coefficient})
        take_step(model, opt, background)
        return flatten(model.parameters())

    off = stepped("task", options, 0)
    results = {}
    for label, name, coefficient, registered_options in cases:
        value = term(s0, name, registered_options)
        params = tuple(s0.parameters())
        derivative = torch.autograd.grad(value, params, allow_unused=True)
        isolated = torch.cat([
            torch.zeros_like(p).reshape(-1) if g is None else g.reshape(-1) for p, g in zip(params, derivative)
        ])
        live = stepped(name, registered_options, coefficient)
        shift = live - off
        norm = float(isolated.norm())
        error = float((shift + lr*coefficient*isolated).abs().max())
        if not math.isfinite(norm) or norm <= 1e-7 or error > 1e-12:
            raise ValueError(f"Update control failed for {label}: norm={norm}, error={error}.")
        results[label] = {"loss": float(value.detach()), "coefficient": coefficient, "isolated_grad_norm": norm,
                          "on_off_update_norm": float(shift.norm()), "max_update_error": error}
    detached = stepped("relation", cases[-2][3], cases[-2][2], disconnect=True)
    if not torch.equal(detached, off) or model_digest(t) != teacher_before or any(p.grad is not None for p in t.parameters()):
        raise ValueError("Detached control or frozen teacher invariant failed.")
    return {"fixed_batch_ids": ids, "draw": asdict(draw), "sgd_learning_rate": lr, "cases": results,
            "detached_relation_equals_off": True, "teacher_unmodified": True}


def checkpoint(student, optimizer, order, pair_rng, device, step, identity, out, data, split, config):
    snapshot = {
        "schema_version": 1, "role": "student", "step": step, "identity": identity, "device": str(device),
        "architecture": architecture(student), "model": student.state_dict(), "optimizer": optimizer.state_dict(),
        "batch_order": order.state_dict(), "rng": rng_state(device, pair_rng), "model_fingerprint": model_digest(student),
        "dev": vision_eval(student, data, split["dev"], config["batch_size"], device),
    }
    name = f"student_{step:06d}.pt"
    atomic_save(out / name, snapshot)
    info = {"step": step, "path": name, "sha256": sha256(out / name), "model_fingerprint": snapshot["model_fingerprint"],
            "dev": snapshot["dev"]}
    append(out / "checkpoints.jsonl", info)
    print(f"pid={os.getpid()} checkpoint={name} step={step}", flush=True)
    return info


def train_run(args, config, data, split, source_hashes, out, details):
    device = torch.device(args.device)
    requested_steps = args.stop_step if args.stop_step is not None else config["student_steps"]
    if not 0 <= requested_steps <= config["student_steps"]:
        raise ValueError("Stop step lies outside the frozen training trajectory.")
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(config["cpu_threads"])
    policy = config["determinism"]
    if policy not in ("strict", "warn_only"):
        raise ValueError("Determinism policy must be strict or warn_only.")
    torch.use_deterministic_algorithms(True, warn_only=policy == "warn_only")
    kernel = dense.KernelSpec(**config["kernel"])
    options = Relations(kernel=kernel, temperature=config["temperature"], huber_delta=config["huber_delta"],
                        **config["sampling"])
    order = BatchOrder(split["train"], config["batch_size"], config["seeds"]["student_order"])
    pair_rng = random.Random(config["seeds"]["pairs"])
    contract = json_hash({"dataset": data.provenance, "split": split, "model_code": source_hashes["src/qrkd/vision_models.py"]})
    teacher, details["teacher"] = prepare_teacher(args, config, data, split, device, out, contract)
    teacher_before = model_digest(teacher)
    seed_global(config["seeds"]["student"])
    student = build_vision_model(config["dataset"], "student").to(device)
    details["student"] = architecture(student)
    if teacher.grid_id != student.grid_id or teacher.input_shape != student.input_shape:
        raise ValueError("Teacher and student lack the same declared image-grid identity.")
    optimizer = torch.optim.Adam(student.parameters(), lr=config["student_lr"], foreach=False)
    identity = {
        "config_sha256": json_hash(config), "dataset_contract_sha256": contract,
        "teacher_sha256": details["teacher"]["sha256"], "training_sources": source_hashes,
    }
    step = 0
    if args.resume is not None:
        saved = read_checkpoint(args.resume)
        if (saved["role"], saved["identity"], saved["architecture"], saved["device"]) != (
            "student", identity, architecture(student), str(device)
        ):
            raise ValueError("Resume checkpoint identity, architecture, or device mismatch.")
        step = saved["step"]
        if not 0 <= step < requested_steps:
            raise ValueError("Resume checkpoint is outside the requested continuation.")
        student.load_state_dict(saved["model"])
        if model_digest(student) != saved["model_fingerprint"]:
            raise ValueError("Resume model contents do not match its fingerprint.")
        optimizer.load_state_dict(saved["optimizer"])
        order.load_state_dict(saved["batch_order"])
        restore_rng(saved["rng"], device, pair_rng)
        details["resume"] = {"file": str(args.resume), "sha256": sha256(args.resume), "step": step}
    elif config["run_controls"]:
        details["controls_path"] = "controls.json"
        write_json(out / details["controls_path"], verify_updates(config, student, teacher, data, split, options))
    details["checkpoints"] = []
    if args.resume is None:
        details["checkpoints"].append(checkpoint(student, optimizer, order, pair_rng, device, 0, identity,
                                                 out, data, split, config))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_wall = time.perf_counter()
    for index in range(step + 1, requested_steps + 1):
        student.train()
        synchronize(device)
        start = time.perf_counter()
        ids = order.next()
        draw = draw_relations(len(ids), options, pair_rng)
        images, labels = data.batch(ids, device, torch.float32)
        logits, terms, relation = vision_terms(
            student, teacher, images, labels, ids, dataset=config["dataset"], grid_id=student.grid_id,
            options=options, draw=draw, coefficients=config["weights"],
        )
        loss = baselines.combine_losses(terms, config["weights"])
        take_step(student, optimizer, loss)
        synchronize(device)
        append(out / "train.jsonl", {"step": index, "epoch": order.epoch, "ids": ids, "draw": asdict(draw),
                                     "loss": float(loss.detach()), "terms": {k: float(v.detach()) for k, v in terms.items()},
                                     "correct": int((logits.detach().argmax(1) == labels).sum()),
                                     "examples": len(ids), "wall_seconds": time.perf_counter() - start,
                                     "relation_metadata": relation})
        if index in config["checkpoints"] or index == requested_steps:
            details["checkpoints"].append(checkpoint(student, optimizer, order, pair_rng, device, index, identity,
                                                     out, data, split, config))
    details["train_elapsed_seconds_including_checkpoints"] = time.perf_counter() - train_wall
    details["completed_step"] = requested_steps
    details["teacher_unchanged"] = teacher_before == model_digest(teacher) == details["teacher"]["fingerprint"]
    details["teacher_gradients_absent"] = all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    if not details["teacher_unchanged"] or not details["teacher_gradients_absent"]:
        raise ValueError("Teacher weights or gradient state changed.")
    if device.type == "cuda":
        details["cuda"] = {
            "name": torch.cuda.get_device_name(device), "runtime": torch.version.cuda,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "method": "Per-process Torch allocator after teacher preparation and student initialization.",
        }


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start, clock, cpu = now(), time.perf_counter(), time.process_time()
    code = git_info(ROOT)
    sources = {name: hashlib_text(ROOT / name) for name in SOURCE_FILES}
    write_json(out / "status.json", {"pid": os.getpid(), "status": "running", "started_at": start})
    print(f"pid={os.getpid()} run={out}", flush=True)
    config, details, failure = None, {}, None
    try:
        config = read_json(args.config)
        write_json(out / "resolved_config.json", config)
        data = load_vision(config["dataset"], args.vision_root)
        split = split_ids(len(data.labels), config["training_examples"], config["development_examples"], config["seeds"]["split"])
        write_json(out / "dataset.json", {**data.provenance, "split_seed": config["seeds"]["split"], **split})
        train_run(args, config, data, split, sources, out, details)
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    status = "failed" if failure else ("succeeded" if details["completed_step"] == config["student_steps"] else "checkpointed")
    manifest = {
        "schema_version": "1.0", "task_id": "TRAIN-001", "attempt_id": "T1", "question_ids": ["A02", "A03", "A04"],
        "phase": "development train-only integration", "evidence_category": "numerical check and tiny exploratory trajectory",
        "run_id": out.name, "status": status, "exit_code": int(failure is not None), "failure": failure,
        "pid": os.getpid(), "started_at": start, "finished_at": now(), "code": code,
        "command_argv": [sys.executable, "-B", "-X", "utf8", *sys.argv],
        "config_sha256": json_hash(config) if config is not None else None,
        "protocol": {"path": PROTOCOL, "sha256": hashlib_text(ROOT / PROTOCOL)}, "source_hashes": sources,
        "environment": {"python": sys.version, "device": args.device, "dtype": "float32",
                        "torch": version("torch"), "torchvision": version("torchvision"), "os": platform.platform(),
                        "lockfile": ENVIRONMENT_LOCK, "lockfile_sha256": sha256(ROOT / ENVIRONMENT_LOCK),
                        "rng": "Python globals, Torch CPU and seeded CUDA state, independent batch and pair RNG"},
        "wall_seconds": time.perf_counter()-clock, "cpu_seconds": time.process_time()-cpu,
        "peak_cpu_resident_memory": peak_process_memory(),
        "artifacts_sha256": {path.name: sha256(path) for path in sorted(out.iterdir())
                             if path.is_file() and path.name != "status.json"},
        "details": details,
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "status.json", {"pid": os.getpid(), "status": status,
                                    "started_at": start, "finished_at": now(), "exit_code": manifest["exit_code"]})
    print(f"pid={os.getpid()} {status}: {out / 'manifest.json'}", flush=True)
    return manifest["exit_code"]


def hashlib_text(path):
    """Match source content across Git checkout newline conversions."""
    import hashlib

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
