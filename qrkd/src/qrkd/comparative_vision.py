"""Official-train MNIST preparation and immutable comparative signal helpers."""

from dataclasses import dataclass
import ctypes
import json
import os
from pathlib import Path
import time

import torch

from . import baselines
from .cli import sha256
from .comparative_design import digest, epoch_order, seed_for
from .training import freeze_teacher, model_digest
from .training_io import atomic_save, load_vision, read_checkpoint
from .vision_models import build_vision_model


DATASET = "mnist"
ADAM = {"lr": 0.001, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _replace_pending(pending, path)


def _replace_pending(pending, path):
    # A short Windows reader or file scanner can hold the old path without delete sharing.
    for attempt in range(21):
        try:
            pending.replace(path)
            break
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 20:
                raise
            time.sleep(0.025)


def save_checkpoint(path, value):
    try:
        atomic_save(path, value)
    except PermissionError as error:
        if (getattr(error, "winerror", None) not in (5, 32, 33)
                or not error.filename2 or Path(error.filename2) != path):
            raise
        _replace_pending(path.with_suffix(path.suffix + ".tmp"), path)


def append_json(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def bind_cpu(logical):
    """Pin BLAS/autograd and the whole CPU process before numerical work."""
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        kernel.GetProcessAffinityMask.argtypes = (
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
        )
        proc = kernel.GetCurrentProcess()
        if not kernel.SetProcessAffinityMask(proc, 1 << logical):
            raise ctypes.WinError(ctypes.get_last_error())
        actual, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(proc, ctypes.byref(actual), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        if actual.value != 1 << logical:
            raise RuntimeError("OS CPU affinity did not match the registered logical core")
    else:
        os.sched_setaffinity(0, {logical})
        if os.sched_getaffinity(0) != {logical}:
            raise RuntimeError("OS CPU affinity did not match the registered logical core")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return {"logical_cpu": logical, "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(), "torch": str(torch.__version__),
            "pid": os.getpid(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


@dataclass(frozen=True)
class Inputs:
    data: object
    ids: dict
    provenance: dict


def official_train_inputs(data_root, ledger_dir):
    manifest_path = ledger_dir / "vision-manifest.json"
    selected_path = ledger_dir / "mnist.selected.json"
    release = read_json(manifest_path)["namespaces"]["mnist"]
    selected_sha = sha256(selected_path)
    if selected_sha != release["files"][selected_path.name]:
        raise ValueError("Official MNIST fit/development index hash does not match the release")
    source = read_json(selected_path)
    data = load_vision(DATASET, data_root)
    train_images = "MNIST/raw/train-images-idx3-ubyte"
    if data.provenance["files"][train_images]["sha256"] != release["sources"][train_images]:
        raise ValueError("Registered index file and train images refer to different source bytes")
    chosen = {lane: source[lane] for lane in ("train", "dev")}
    for lane, count_cap in (("train", 8192), ("dev", 2048)):
        ids = chosen[lane]
        facts = release["selected"][lane]
        if (not 0 < facts["unique_groups"] <= count_cap or len(ids) != facts["physical_rows"]
                or len(ids) != len(set(ids))
                or any(type(row) is not int or not 0 <= row < len(data.labels) for row in ids)):
            raise ValueError(f"Invalid official-training physical records for {lane}")
    if set(chosen["train"]) & set(chosen["dev"]):
        raise ValueError("Fit and development physical rows must be disjoint")
    provenance = {"selected_path": str(selected_path), "selected_sha256": selected_sha,
                  "release_path": str(manifest_path), "release_sha256": sha256(manifest_path),
                  "eligible_counts": {lane: release["selected"][lane] for lane in chosen},
                  "id_hashes": {lane: digest(ids) for lane, ids in chosen.items()}, "source": data.provenance}
    return Inputs(data, chosen, provenance)


def initialized_student(study, paired_seed):
    init_seed = seed_for(study, paired_seed, "initialization")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        return build_vision_model(DATASET, "student")


def prepare_teacher(inputs, registration, out):
    """Train the comparative task-only teacher on every eligible fit row each epoch."""
    spec = registration["native_training"]["vision"]
    study = registration["study_id"]
    ids = inputs.ids["train"]
    started = time.perf_counter()
    cpu_started = time.process_time()
    schedule = [epoch_order(ids, study, spec["teacher_order_seed"], "teacher-order", epoch)
                for epoch in range(spec["teacher_epochs"])]
    identity = {"study": study, "registration": digest(registration),
                "fit_ids": digest(ids), "data": inputs.provenance["source"],
                "schedule_sha256": digest(schedule), "optimizer": "Adam", "optimizer_args": ADAM,
                "seed": spec["teacher_init_seed"]}
    identity_hash = digest(identity)
    final = out / "teacher.pt"
    if final.exists():
        return load_prepared_teacher(final, inputs, registration)[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec["teacher_init_seed"])
        teacher = build_vision_model(DATASET, "teacher")
    init = model_digest(teacher)
    optimizer = torch.optim.Adam(teacher.parameters(), **ADAM)
    latest = out / "teacher.latest.pt"
    history = []
    if latest.exists():
        data = read_checkpoint(latest)
        if data["identity_hash"] != identity_hash or data["init_hash"] != init:
            raise ValueError("Teacher preparation cannot resume with changed inputs or initialization")
        teacher.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        history = data["history"]
    setup = {"identity": identity, "identity_hash": identity_hash, "initialization_sha256": init,
             "architecture": teacher.architecture_id, "tap": teacher.feature_layer,
             "feature_shape": list(teacher.feature_shape), "batches_per_epoch": (
                 len(ids) + spec["teacher_batch"] - 1) // spec["teacher_batch"]}
    plan_path = out / "teacher-plan.json"
    if not plan_path.exists():
        write_json(plan_path, {**setup, "fit_only": True, "ordered_rows_by_epoch": schedule})
    final_history_wall = sum(item["active_wall_s"] for item in history)
    final_history_cpu = sum(item["active_cpu_s"] for item in history)
    for epoch in range(len(history), len(schedule)):
        begin, cpu_begin = time.perf_counter(), time.process_time()
        cumulative_loss, updates = 0.0, 0
        for start in range(0, len(ids), spec["teacher_batch"]):
            indices = schedule[epoch][start:start + spec["teacher_batch"]]
            images, labels = inputs.data.batch(indices, "cpu", torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = baselines.task_cross_entropy(teacher(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite teacher objective")
            loss.backward()
            optimizer.step()
            cumulative_loss += loss.item() * len(indices)
            updates += 1
        record = {"completed_epochs": epoch + 1, "training_ce": cumulative_loss / len(ids),
                  "examples": len(ids), "updates": updates, "active_wall_s": time.perf_counter() - begin,
                  "active_cpu_s": time.process_time() - cpu_begin}
        history.append(record)
        save_checkpoint(latest, {"model": teacher.state_dict(), "optimizer": optimizer.state_dict(),
                             "history": history, "identity_hash": identity_hash, "init_hash": init})
        append_json(out / "teacher-progress.jsonl", record)
        print(json.dumps({"teacher_epoch": record}), flush=True)
    freeze_teacher(teacher)
    receipt = {**setup, "completed_epochs": len(history), "fit_only": True, "epochs": history,
               "model_sha256": model_digest(teacher),
               "active_wall_s": final_history_wall + time.perf_counter() - started,
               "active_cpu_s": final_history_cpu + time.process_time() - cpu_started}
    save_checkpoint(final, {"model": teacher.state_dict(), "receipt": receipt})
    write_json(out / "teacher-receipt.json", {**receipt, "checkpoint_sha256": sha256(final)})
    return receipt


def load_prepared_teacher(checkpoint, inputs, registration):
    saved = read_checkpoint(checkpoint)
    receipt = saved["receipt"]
    identity = receipt["identity"]
    spec = registration["native_training"]["vision"]
    if (identity["registration"] != digest(registration) or identity["fit_ids"] != digest(inputs.ids["train"])
            or identity["data"] != inputs.provenance["source"] or receipt["completed_epochs"] != spec["teacher_epochs"]
            or not receipt["fit_only"]):
        raise ValueError("Teacher checkpoint does not match the prospective comparative fit identity")
    teacher = build_vision_model(DATASET, "teacher")
    teacher.load_state_dict(saved["model"])
    if receipt["model_sha256"] != model_digest(teacher):
        raise ValueError("Teacher checkpoint tensor digest mismatch")
    freeze_teacher(teacher)
    return teacher, receipt
