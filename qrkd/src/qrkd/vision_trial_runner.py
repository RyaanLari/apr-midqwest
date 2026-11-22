"""Checkpointed epoch shards for the frozen REP-001 vision queue."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback

import torch

from . import baselines, dense
from .cli import git_info, read_json, sha256, write_json
from .instrumentation_resources import peak_process_memory
from .training import BatchOrder, Relations, draw_relations, model_digest, restore_rng, rng_state, vision_terms
from .training_io import ROOT, atomic_save, json_hash, read_checkpoint
from .training_vision import architecture, hashlib_text, seed_global, synchronize
from .vision_models import build_vision_model
from .vision_trial import ResidentVision, evaluate, frozen_split, objective, optimize, vision_identity
from .vision_trial_cache import load_teacher_cache


MODULES = (
    "src/qrkd/training.py", "src/qrkd/training_io.py", "src/qrkd/training_vision.py",
    "src/qrkd/vision_trial.py", "src/qrkd/vision_trial_cache.py", "src/qrkd/vision_trial_runner.py",
    "src/qrkd/vision_models.py", "src/qrkd/baselines.py", "src/qrkd/dense.py", "src/qrkd/features.py",
    "scripts/run_vision_trial.py",
)
TERMS = ("task", "output_kd", "rkd_distance", "rkd_angle", "relation")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def lock(path):
    """Hold a process-scoped advisory lock, released by the OS after interruption."""
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


def setup(device, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.90, device)


def inputs(config, data, source_hashes):
    split = frozen_split(data, config["dev_count"], config["split_seed"], config["batch_size"])
    if len(split["train"]) != config["train_count"]:
        raise ValueError("Actual train counts disagree with the frozen queue.")
    contract = vision_identity(data, split, source_hashes["src/qrkd/vision_models.py"])
    return split, contract


def make_optimizer(config, model):
    return torch.optim.Adam(
        model.parameters(), lr=config["lr"], betas=tuple(config["betas"]), eps=config["eps"],
        weight_decay=config["weight_decay"], foreach=False,
    )


def options(config):
    return Relations(kernel=dense.KernelSpec(**config["kernel"]), temperature=config["temperature"],
                     huber_delta=config["huber_delta"], **config["sampling"])


def parity_check(student, teacher, data, ids, archive, config, relations):
    """Compare actual cached and accepted live paths before the first student update."""
    x, y = data.batch(ids)
    draw = draw_relations(len(ids), relations, random.Random(config["pair_seed"]))
    weights = {"task": 0.5, "output_kd": 0.5, "rkd_distance": 0.1, "rkd_angle": 0.1, "relation": 0.1}
    student.eval()
    _, fast, _ = objective(student, x, y, ids, archive=archive, weights=weights,
                           options=relations, draw=draw, dataset=config["dataset"])
    _, live, _ = vision_terms(student, teacher, x, y, ids, dataset=config["dataset"], grid_id=student.grid_id,
                              options=relations, draw=draw, coefficients=weights)
    fast_grad = torch.autograd.grad(baselines.combine_losses(fast, weights), tuple(student.parameters()))
    live_grad = torch.autograd.grad(baselines.combine_losses(live, weights), tuple(student.parameters()))
    loss_error = {key: float((fast[key] - live[key]).detach().abs()) for key in weights}
    grad_error = max(float((a-b).abs().max()) for a, b in zip(fast_grad, live_grad))
    if max(loss_error.values()) > 1e-6 or grad_error > 2e-5:
        raise ValueError(f"Cached training-path equality failed: {loss_error}, grad={grad_error}")
    return {"ids": ids, "draw": asdict(draw), "loss_max_error_by_term": loss_error,
            "max_gradient_error": grad_error, "tolerances": {"loss":1e-6, "gradient":2e-5}}


def profile(config, data, split, device, output, steps=8):
    """Train-only timing with a throwaway teacher initialization and no scientific scores."""
    cfg = dict(config)
    cfg["role"] = "teacher"
    seed_global(cfg["teacher_seed"])
    model = build_vision_model(cfg["dataset"], "teacher").to(device).train()
    optimizer = make_optimizer(cfg, model)
    order = BatchOrder(split["train"], cfg["batch_size"], cfg["order_seed"])
    log = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(steps):
        synchronize(device)
        begin = time.perf_counter()
        x, y = data.batch(order.next())
        loss = baselines.task_cross_entropy(model(x), y)
        optimize(model, optimizer, loss, strict_grad_check=step == 0)
        synchronize(device)
        log.append(time.perf_counter() - begin)
    return {"dataset":cfg["dataset"], "stage":"teacher CE and Adam", "seconds":log,
            "batch_size":cfg["batch_size"], "peak_allocated_bytes":(
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            )}


def record_disk(out):
    return {path.name: sha256(path) for path in sorted(out.iterdir())
            if path.is_file() and path.name not in {"manifest.json", "status.json", ".writer.lock"}}


def run_trial(config, data, split, contract, sources, queue_identity, run_root, device, *,
              teacher_path=None, cache_bundle=None, deadline=None, stop_file=None, interval=128):
    if config["confirmation_access"] != "disabled" or config["dtype"] != "float32" or config["optimizer"] != "Adam":
        raise ValueError("Runner supports preregistered train/dev-only float32 Adam trials.")
    if device.type != config["device"]:
        raise ValueError("Use the registered device; profile other hardware separately.")
    out = run_root / config["trial_id"]
    out.mkdir(parents=True, exist_ok=True)
    with lock(out / ".writer.lock"):
        manifest_path = out / "manifest.json"
        if manifest_path.is_file() and read_json(manifest_path)["status"] == "succeeded":
            return "succeeded"
        return _run_locked(config, data, split, contract, sources, queue_identity, out, device,
                           teacher_path=teacher_path, cache_bundle=cache_bundle, deadline=deadline,
                           stop_file=stop_file, interval=interval)


def _run_locked(config, data, split, contract, sources, queue_identity, out, device, *,
                teacher_path, cache_bundle, deadline, stop_file, interval):
    code, started, wall, cpu = git_info(ROOT), utc(), time.perf_counter(), time.process_time()
    details, error, status = {}, None, "failed"
    step = 0
    attempt = len((out / "segments.jsonl").read_text(encoding="utf-8").splitlines()) + 1 if (out / "segments.jsonl").exists() else 1
    status_file = out / "status.json"
    latest = out / "checkpoint_latest.pt"
    write_json(status_file, {"pid":os.getpid(), "status":"running", "attempt":attempt, "started_at":started,
                             "recovery_path":str(latest)})
    print(f"pid={os.getpid()} trial={config['trial_id']} log={out} recovery={latest}", flush=True)
    try:
        if not (out / "resolved_config.json").is_file():
            write_json(out / "resolved_config.json", config)
            labels = {
                key: data.labels[torch.as_tensor(ids, dtype=torch.long, device=device)].bincount(minlength=10).tolist()
                for key, ids in split.items()
            }
            write_json(out / "dataset.json", {**data.provenance, "split":split, "class_counts":labels,
                                             "split_seed":config["split_seed"], "data_contract":contract})
        elif read_json(out / "resolved_config.json") != config:
            raise ValueError("Stored trial recipe disagrees with the frozen queue.")
        student = config["role"] == "student"
        active_aux = student and any(config["weights"].get(k, 0) for k in TERMS[1:])
        if active_aux and cache_bundle is None:
            raise ValueError("A frozen semantic teacher cache is required for active auxiliary losses.")
        archive, teacher, cache_evidence = cache_bundle if active_aux else (None, None, None)
        teacher_sha = cache_evidence["teacher_sha256"] if active_aux else (sha256(teacher_path) if teacher_path else None)
        identity = {"config_sha256":json_hash(config), "split":contract, "teacher_sha256":teacher_sha,
                    "sources":sources, "queue":queue_identity, "device":str(device)}
        seed = config["student_seed"] if student else config["teacher_seed"]
        seed_global(seed)
        model = build_vision_model(config["dataset"], config["role"]).to(device)
        initial = model_digest(model)
        details = {"architecture":architecture(model), "initial_fingerprint":initial, "teacher_cache":cache_evidence}
        optimizer = make_optimizer(config, model)
        order = BatchOrder(split["train"], config["batch_size"], config["order_seed"])
        pair_rng = random.Random(config["pair_seed"])
        relations = options(config)
        total_epochs = config["epochs"]
        steps_per_epoch = len(split["train"]) // config["batch_size"]
        total_steps = steps_per_epoch * total_epochs
        totals = torch.zeros(3 + len(TERMS), dtype=torch.float64, device=device)
        history = []
        digest = "0" * 64
        epoch_elapsed = 0.0
        if latest.is_file():
            saved = read_checkpoint(latest)
            if (saved["identity"], saved["initial_fingerprint"]) != (identity, initial):
                raise ValueError("Checkpoint sources, weights or schedule identity differs.")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            order.load_state_dict(saved["batch_order"])
            restore_rng(saved["rng"], device, pair_rng)
            step, history, digest = saved["step"], saved["history"], saved["draw_digest"]
            totals.copy_(saved["totals"].to(device))
            epoch_elapsed = saved["epoch_elapsed"]
        if active_aux:
            if (out / "cached_equivalence.json").is_file():
                details["cached_equivalence"] = read_json(out / "cached_equivalence.json")
            else:
                details["cached_equivalence"] = parity_check(model, teacher, data, split["train"][:config["batch_size"]],
                                                              archive, config, relations)
                write_json(out / "cached_equivalence.json", details["cached_equivalence"])

        def save():
            payload = {"identity":identity, "initial_fingerprint":initial, "step":step,
                       "model":model.state_dict(), "optimizer":optimizer.state_dict(), "batch_order":order.state_dict(),
                       "rng":rng_state(device, pair_rng), "draw_digest":digest, "history":history,
                       "totals":totals.cpu(), "epoch_elapsed":epoch_elapsed}
            atomic_save(latest, payload)
            write_json(out / "epochs.json", history)
            write_json(status_file, {"pid":os.getpid(), "status":"running", "attempt":attempt, "step":step,
                                     "total_steps":total_steps, "epoch":len(history), "updated_at":utc(),
                                     "recovery_path":str(latest)})
            return payload

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        epoch_start = time.perf_counter()
        while step < total_steps:
            model.train()
            sample_ids = order.next()
            x, y = data.batch(sample_ids)
            weights = config["weights"]
            draw = draw_relations(len(sample_ids), relations, pair_rng) if student else None
            if draw is None:
                logits = model(x)
                terms = {"task":baselines.task_cross_entropy(logits, y)}
            else:
                logits, terms, _ = objective(model, x, y, sample_ids, archive=archive, weights=weights,
                                             options=relations, draw=draw, dataset=config["dataset"])
            loss = baselines.combine_losses(terms, weights)
            optimize(model, optimizer, loss, strict_grad_check=step % interval == 0)
            step += 1
            record = {"step":step, "ids":sample_ids, "draw":asdict(draw) if draw is not None else None}
            digest = hashlib.sha256(bytes.fromhex(digest) + bytes.fromhex(json_hash(record))).hexdigest()
            with torch.no_grad():
                totals[0] += loss.detach() * len(sample_ids)
                totals[1] += (logits.argmax(1) == y).sum()
                totals[2] += len(sample_ids)
                for pos, key in enumerate(TERMS, 3):
                    if key in terms:
                        totals[pos] += terms[key].detach() * len(sample_ids)
            boundary = step % steps_per_epoch == 0
            requested_stop = (deadline is not None and time.monotonic() >= deadline) or (
                stop_file is not None and stop_file.exists()
            )
            if boundary or requested_stop or step % interval == 0:
                synchronize(device)
                epoch_elapsed += time.perf_counter()-epoch_start
                if boundary:
                    v = totals.tolist()
                    epoch = step // steps_per_epoch
                    dev_start = time.perf_counter()
                    dev = evaluate(model, data, split["dev"], config["batch_size"])
                    if v[2] != len(split["train"]):
                        raise ValueError("Completed epoch count mismatch.")
                    history.append({"epoch":epoch, "step":step, "train_examples":int(v[2]), "online_train_accuracy":v[1]/v[2],
                                    "avg_objective":v[0]/v[2], "train_loss_terms":{k:v[i]/v[2] for i,k in enumerate(TERMS,3)
                                                                               if weights.get(k,0)},
                                    "dev":dev, "train_wall_seconds":epoch_elapsed,
                                    "dev_wall_seconds":time.perf_counter()-dev_start, "draw_digest":digest})
                    totals.zero_()
                    epoch_elapsed = 0.0
                payload = save()
                if boundary:
                    atomic_save(out / f"checkpoint_epoch_{epoch:02d}.pt", payload)
                    print(f"pid={os.getpid()} trial={config['trial_id']} epoch={epoch}/{total_epochs} "
                          f"step={step} wall={history[-1]['train_wall_seconds']:.3f}s", flush=True)
                if requested_stop:
                    break
                epoch_start = time.perf_counter()
        details.update(completed_step=step, total_steps=total_steps, completed_epochs=len(history),
                       current_model_fingerprint=model_digest(model), draw_digest=digest)
        if teacher is not None and (model_digest(teacher) != cache_evidence["teacher_fingerprint"] or
                                    any(p.grad is not None or p.requires_grad for p in teacher.parameters())):
            raise RuntimeError("The cached teacher changed during student updates.")
        if step == total_steps:
            end_model = out / ("student.pt" if student else "teacher.pt")
            atomic_save(end_model, {"role":config["role"], "dataset_contract":contract,
                                    "architecture":architecture(model), "state":model.state_dict(),
                                    "fingerprint":details["current_model_fingerprint"], "epochs":total_epochs,
                                    "seed":seed, "dev":history[-1]["dev"], "identity":identity})
            details["final_checkpoint"] = {"path":end_model.name, "sha256":sha256(end_model)}
            details["final_full_train"] = evaluate(model, data, split["train"], config["batch_size"])
            status = "succeeded"
        else:
            status = "checkpointed"
    except (Exception, KeyboardInterrupt) as failure:
        error = f"{type(failure).__name__}: {failure}"
        traceback.print_exc()
    resources = {"wall_seconds": time.perf_counter()-wall, "cpu_seconds":time.process_time()-cpu,
                 "peak_cpu_resident":peak_process_memory()}
    if device.type == "cuda":
        resources["cuda"] = {"name":torch.cuda.get_device_name(device), "runtime":torch.version.cuda,
                             "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                             "peak_reserved_bytes":torch.cuda.max_memory_reserved(device),
                             "allocator_fraction":0.90, "measurement":"Torch process allocator high-water marks"}
    append(out / "segments.jsonl", {"attempt":attempt, "status":status, "started_at":started, "completed_at":utc(),
                                   "pid":os.getpid(), "final_step":step, "resources":resources, "failure":error})
    receipt = {"schema_version":"1.0", "task_id":"REP-001", "protocol_id":config["protocol_id"],
               "trial_id":config["trial_id"], "status":status, "exit_code":1 if error else 0,
               "hardware_evidence_scope":"Local train/dev exploratory runs; official test not read",
               "failure":error, "code":code, "sources":sources, "queue":queue_identity, "resources":resources,
               "config_sha256":json_hash(config), "details":details, "pid":os.getpid(),
               "started_at":started, "finished_at":utc(), "argv":[sys.executable,"-B","-X","utf8",*sys.argv],
               "runtime":{"torch":torch.__version__, "python":sys.version, "os":platform.platform(),
                          "device":str(device), "cuda_determinism":"warn-only" if device.type == "cuda" else None},
               "artifacts_sha256":record_disk(out)}
    write_json(manifest_path := out / "manifest.json", receipt)
    write_json(status_file, {"pid":os.getpid(), "status":status, "completed_step":step, "attempt":attempt,
                             "finished_at":utc(), "exit_code":receipt["exit_code"], "manifest":str(manifest_path)})
    print(f"pid={os.getpid()} trial={config['trial_id']} {status} step={step}", flush=True)
    return status
