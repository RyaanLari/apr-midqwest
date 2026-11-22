"""Durable one-slot language runs and equal-compute charge ledger."""

from dataclasses import asdict, dataclass
import json
import math
import time
import traceback

import torch

from . import comparative_relations as relations
from .cli import sha256
from .comparative_design import digest, registered_queue
from .comparative_language import ADAMW, development_windows
from .comparative_language_train import AdministrativePause, evaluate, prepared_language_transform, train_update
from .comparative_vision import append_json, read_json, save_checkpoint, write_json
from .training import model_digest
from .training_io import read_checkpoint


@dataclass
class LanguageJobs:
    teacher: torch.nn.Module
    make_student: object
    train_tokens: dict
    dev_windows: list
    dev_keys: list
    schedules: dict
    identity: dict
    registration: dict
    execution: dict
    runtime: dict
    output: object
    pad: int


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cost_history(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def run_language_job(jobs, trial, remaining, stop=lambda: False):
    root = jobs.output / trial.phase / trial.id
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "receipt.json"
    if marker.exists():
        return read_json(marker)
    progress = root / "progress.jsonl"
    pauses = root / "administrative-pauses.jsonl"
    preserved = [*_cost_history(progress), *_cost_history(pauses)]
    carry_wall = max((row["active_wall_s"] for row in preserved), default=0.0)
    carry_cpu = max((row["active_cpu_s"] for row in preserved), default=0.0)
    started, cpu_start = time.perf_counter(), time.process_time()
    elapsed = lambda: carry_wall + time.perf_counter() - started
    cpu_elapsed = lambda: carry_cpu + time.process_time() - cpu_start
    spec = jobs.registration["native_training"]["language"]
    definitions = jobs.registration["losses"]
    batches, manifest = jobs.schedules[trial.seed]
    device = next(jobs.teacher.parameters()).device
    setup_path, checkpoint = root / "setup.json", root / "student.latest.pt"
    stochastic_seed = manifest["seeds_epoch_zero"]["dropout"]
    status, error, dev, fit_info = "failed", None, None, {}
    step, tokens, accepted_updates = 0, 0, 0
    final_digest = None
    try:
        student = jobs.make_student(trial.seed)
        torch.manual_seed(stochastic_seed)
        optimizer = torch.optim.AdamW(student.parameters(), **ADAMW)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        identity = {**jobs.identity, "job_id": trial.id, "trial": asdict(trial),
                    "initialization_sha256": model_digest(student),
                    "architecture": student.config.to_dict(), "schedule_sha256": manifest["schedule_sha256"],
                    "parameters": sum(p.numel() for p in student.parameters()),
                    "tap": {"student": ["ln_f", student.config.n_embd],
                            "teacher": ["ln_f", jobs.teacher.config.n_embd]},
                    "optimizer": {**ADAMW, "betas": list(ADAMW["betas"])}}
        if setup_path.exists() and digest(read_json(setup_path)["identity"]) != digest(identity):
            raise ValueError("Language retry changed the student, data, backend or optimizer identity")
        if not setup_path.exists():
            write_json(setup_path, {"identity": identity, "runtime": jobs.runtime})
        if checkpoint.exists():
            saved = read_checkpoint(checkpoint)
            if digest(saved["identity"]) != digest(identity):
                raise ValueError("Checkpoint identity mismatch")
            student.load_state_dict(saved["student"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            raw_fit, fit_info = saved["fit_state"], saved["fit_info"]
            step, tokens, accepted_updates = saved["step"], saved["owned_tokens"], saved["applied_updates"]
            carry_wall = max(carry_wall, saved["active_wall_s"])
            carry_cpu = max(carry_cpu, saved["active_cpu_s"])
        else:
            raw_fit, fit_info = prepared_language_transform(jobs.teacher, student, jobs.train_tokens, jobs.pad,
                                                             trial, jobs.registration)
        ready_fit = relations.fixed_transform(raw_fit, next(student.parameters()))
        checkpoint_every = (jobs.execution["checkpoint_every_fixed_trial_updates"] if trial.phase == "trial"
                            else jobs.execution["checkpoint_every_equal_compute_updates"])
        def save_model():
            save_checkpoint(checkpoint, {
                "identity": identity, "step": step, "owned_tokens": tokens, "applied_updates": accepted_updates,
                "active_wall_s": elapsed(), "active_cpu_s": cpu_elapsed(), "student": student.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "fit_state": raw_fit, "fit_info": fit_info,
            })

        status = "censored"
        last_checkpoint = step if checkpoint.exists() else None
        for batch in batches[step:]:
            if elapsed() >= remaining or stop():
                break
            result = train_update(jobs.teacher, student, optimizer, scaler, batch, jobs.pad, spec, definitions,
                                  trial, ready_fit)
            _sync(device)
            step += 1
            accepted_updates += int(result["optimizer_applied"])
            tokens += result["valid_targets"]
            saved_here = step % checkpoint_every == 0 or step == len(batches) or stop()
            if saved_here:
                save_model()
                last_checkpoint = step
            append_json(progress, {"step": step, "owned_tokens_so_far": tokens, "applied_updates": accepted_updates,
                                   "result": result, "checkpoint_written": saved_here,
                                   "active_wall_s": elapsed(), "active_cpu_s": cpu_elapsed()})
        if stop() and elapsed() < remaining:
            if last_checkpoint != step:
                save_model()
            raise AdministrativePause("Pause at a completed training-update boundary")
        if step == len(batches):
            if tokens != manifest["owned_tokens"]:
                raise ValueError("Completed target dose differs from frozen schedule")
            if elapsed() < remaining and accepted_updates:
                dev = evaluate(student, jobs.dev_windows, jobs.dev_keys, jobs.pad,
                               jobs.execution["development_logit_tile_tokens"], stop,
                               microbatch_rows=jobs.execution["development_microbatch_rows"])
                _sync(device)
                status = "complete" if elapsed() < remaining else "censored"
        final_digest = model_digest(student)
    except AdministrativePause as paused:
        _sync(device)
        if elapsed() >= remaining:
            status = "censored"
        else:
            state = {"job_id": trial.id, "status": "administrative_pause", "step": step, "owned_train_tokens": tokens,
                     "applied_updates": accepted_updates, "starting_allowance_s": remaining if remaining != math.inf else None,
                     "active_wall_s": elapsed(), "active_cpu_s": cpu_elapsed(),
                     "reason": str(paused), "resume_from": str(checkpoint), "runtime": jobs.runtime}
            append_json(pauses, state)
            return state
    except Exception:
        error, status = traceback.format_exc(), "failed"
        _sync(device)
    checkpoint_sha = sha256(checkpoint) if checkpoint.exists() else None
    total_cost = elapsed()
    record = {"job_id": trial.id, "trial": asdict(trial), "status": status, "steps": step,
              "applied_updates": accepted_updates, "owned_train_tokens": tokens, "development": dev, "error": error,
              "active_wall_s": total_cost, "active_cpu_s": cpu_elapsed(), "prior_run_measured_wall_s": carry_wall,
              "checkpoint_sha256": checkpoint_sha, "final_model_tensor_sha256": final_digest,
              "fit_transform": fit_info, "schedule_sha256": manifest["schedule_sha256"], "runtime": jobs.runtime}
    if remaining != math.inf:
        record.update({"starting_remaining_wall_s": remaining, "overrun_wall_s": max(0, total_cost - remaining)})
        if record["status"] == "complete" and total_cost > remaining:
            record["status"] = "censored"
    write_json(marker, record)
    return record


def run_language_queue(jobs, phase, design, calibration, load_cost, maximum, stop=lambda: False):
    path = jobs.output / phase
    path.mkdir(exist_ok=True)
    cap = jobs.registration["resources"]["language_equal_compute_group_seconds"]
    plan = registered_queue(design, phase)
    groups = sorted({trial.group for trial in plan})
    invocations = jobs.output / f"{phase}-process-cost.jsonl"
    append_json(invocations, load_cost)
    actual_loads = _cost_history(invocations)
    compact_key = "measured_active_wall_s"
    common_wall = calibration["setup_wall_s"] + calibration[compact_key] + sum(x["wall_s"] for x in actual_loads)
    common_cpu = calibration["setup_cpu_s"] + calibration["measured_active_cpu_s"] + sum(
        x["cpu_s"] for x in actual_loads)
    consumed = dict.fromkeys(groups, common_wall)
    results = {}
    for item in plan:
        marker = path / item.id / "receipt.json"
        if marker.exists():
            record = read_json(marker)
            if record["trial"] != asdict(item):
                raise ValueError("Existing language outcome belongs to a different protocol slot")
            results[item.id] = record
            consumed[item.group] += record["active_wall_s"]

    def snapshot():
        payload = {"phase": phase, "scheduled": len(plan), "recorded": len(results),
                   "common_wall_s_each_group": common_wall, "common_cpu_s_each_group": common_cpu,
                   "common_prep_shared_charge_count": 1, "group_cold_wall_s": consumed,
                   "group_wall_ceiling_s": cap if phase == "compute" else None,
                   "jobs": [{k: value[k] for k in ("job_id", "status", "steps", "owned_train_tokens", "applied_updates",
                                                    "active_wall_s", "active_cpu_s", "development", "error")}
                            for value in results.values()]}
        write_json(path / "summary.json", payload)

    snapshot()
    started = 0
    for item in plan:
        if item.id in results:
            continue
        available = cap - consumed[item.group] if phase == "compute" else math.inf
        if available <= 0:
            continue
        if stop() or (maximum is not None and started >= maximum):
            break
        record = run_language_job(jobs, item, available, stop)
        if record["status"] == "administrative_pause":
            print(json.dumps(record), flush=True)
            break
        results[item.id] = record
        consumed[item.group] += record["active_wall_s"]
        snapshot()
        started += 1
        dev = record["development"]
        print(json.dumps({"job": item.id, "status": record["status"], "steps": record["steps"],
                          "owned": record["owned_train_tokens"], "active_wall_s": record["active_wall_s"],
                          "development_nll": dev["mean_nll"] if dev else None, "error": record["error"]}), flush=True)
    return len(results)
