"""Paired BASE-002 MNIST objectives and durable student training units."""

from dataclasses import asdict
import math
import random
import time

import torch

from . import baselines, comparative_relations as relations, dense, features
from .cli import sha256
from .comparative_design import R1, RKD, digest, resolve_trial, seed_for, training_batches
from .comparative_vision import (ADAM, DATASET, append_json, initialized_student,
                                 read_json, save_checkpoint, write_json)
from .training import Relations, draw_relations, grouped_image_bank, model_digest
from .training_io import read_checkpoint


def paired_schedule(inputs, registration, seed):
    native = registration["native_training"]["vision"]
    study = registration["study_id"]
    seeds = {stream: seed_for(study, seed, stream) for stream in
             ("initialization", "batch-order", "tuple-construction", "dropout", "negative-controls")}
    generator = random.Random(seeds["tuple-construction"])
    spec = Relations(native["group_size"], native["dense_pairs"], native["rkd_pairs"],
                     native["rkd_triplets"], dense.KernelSpec(native["n_qubits"]), 2, 1)
    schedule = [(epoch, rows, draw_relations(len(rows), spec, generator)) for epoch, rows in
                training_batches(inputs.ids["train"], study=study, seed=seed,
                                 batch_size=native["student_batch"], steps=native["updates"])]
    recorded = [{"epoch": epoch, "ids": rows, "tuples": asdict(draw)} for epoch, rows, draw in schedule]
    return schedule, {"hash": digest(recorded), "seeds_epoch_zero": seeds, "steps": recorded}


def _bank(model, tap, ids, group):
    return grouped_image_bank(tap, ids, dataset=DATASET, layer=model.feature_layer,
                              grid_id=model.grid_id, group_size=group)


def vision_loss(student, teacher, images, labels, example_ids, trial, registration, draw,
                calibration, *, relation_override=None):
    """Normal training entry point, with an explicit hook for preregistered geometry substitutions."""
    if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
        raise ValueError("Expected the common frozen teacher in evaluation mode")
    native = registration["native_training"]["vision"]
    definitions = registration["losses"]
    use_rkd = trial.family == RKD
    auxiliary = bool(trial.beta or trial.relation_coefficient or use_rkd)
    logits_s, tap_s = student.forward_features(images)
    if auxiliary:
        with torch.no_grad():
            logits_t, tap_t = teacher.forward_features(images)
    terms = {"task": baselines.task_cross_entropy(logits_s, labels)}
    coefficients = {"task": 1 - trial.beta}
    if trial.beta:
        terms["output_kd"] = baselines.output_kd(logits_s, logits_t, temperature=trial.temperature)
        coefficients["output_kd"] = trial.beta
    if use_rkd:
        sb, tb = _bank(student, tap_s, example_ids, 1), _bank(teacher, tap_t, example_ids, 1)
        if sb.keys != tb.keys:
            raise ValueError("RKD singleton sample identities differ")
        s, t = relations.prepare_rows(sb.values), relations.prepare_rows(tb.values.detach())
        for tag, tuples, fn in (("rkd_distance", draw.distance, baselines.rkd_distance),
                                ("rkd_angle", draw.angle, baselines.rkd_angle)):
            terms[tag] = fn(s, t, torch.tensor(tuples, dtype=torch.long, device=s.device),
                            delta=definitions["huber_delta"])
            coefficients[tag] = definitions[tag + "_weight"]
    if trial.relation_coefficient:
        if relation_override is None:
            group = native["group_size"]
            sb, tb = _bank(student, tap_s, example_ids, group), _bank(teacher, tap_t, example_ids, group)
            pairs = features.indexed_pairs(sb.keys, draw.quantum)
            matched = features.pair_features(tb, sb, pairs)
            terms["relation"] = relations.relation_term(
                sb.values, tb.values, matched.student_indices, matched.teacher_indices, trial,
                calibration, definitions, native["n_qubits"])
        else:
            terms["relation"] = relation_override(tap_s, tap_t.detach(), example_ids, draw, trial)
        coefficients["relation"] = trial.relation_coefficient
    return baselines.combine_losses(terms, coefficients), terms


def one_update(student, teacher, optimizer, data, ids, draw, trial, registration, calibration):
    images, targets = data.batch(ids, "cpu", torch.float32)
    optimizer.zero_grad(set_to_none=True)
    loss, terms = vision_loss(student, teacher, images, targets, ids, trial, registration, draw, calibration)
    loss.backward()
    if not torch.isfinite(loss) or any(not torch.isfinite(p.grad).all() for p in student.parameters()
                                       if p.grad is not None):
        raise FloatingPointError("Nonfinite vision objective or student gradient")
    if any(parameter.grad is not None for parameter in teacher.parameters()):
        raise RuntimeError("Frozen teacher unexpectedly received a gradient")
    optimizer.step()
    return {"objective": loss.detach().item(), **{k: v.detach().item() for k, v in terms.items()}}


@torch.no_grad()
def calibration_rows(family, teacher, student, inputs, registration):
    settings = registration["losses"]["calibration_vision"]
    native = registration["native_training"]["vision"]
    batch = native["student_batch"]
    ids = inputs.ids["train"][:settings["training_examples"]]
    if len(ids) != settings["training_examples"] or len(ids) % batch:
        raise ValueError("Training-only fit calibration requires all registered whole batches")
    observed_student, observed_teacher = [], []
    student_passes = 0
    for start in range(0, len(ids), batch):
        indices = ids[start:start+batch]
        images, _ = inputs.data.batch(indices, "cpu", torch.float32)
        _, tap_t = teacher.forward_features(images)
        tb = _bank(teacher, tap_t, indices, settings["group_size"])
        observed_teacher.append(tb.values)
        if family == "feature_match":
            _, tap_s = student.forward_features(images)
            sb = _bank(student, tap_s, indices, settings["group_size"])
            if sb.keys != tb.keys:
                raise ValueError("Calibration teacher/student group identities differ")
            observed_student.append(sb.values)
            student_passes += 1
    t = torch.cat(observed_teacher)
    s = torch.cat(observed_student) if observed_student else t
    return s, t, {"fit_rows": len(ids), "aligned_group_count": len(t), "training_ids_sha256": digest(ids),
                  "teacher_passes": len(observed_teacher), "student_passes": student_passes,
                  "student_width": s.shape[1], "teacher_width": t.shape[1], "trainable_parameters_added": 0}


@torch.no_grad()
def evaluate(student, inputs, batch_size):
    student.eval()
    ids = inputs.ids["dev"]
    correct = 0
    total_ce = []
    for start in range(0, len(ids), batch_size):
        images, targets = inputs.data.batch(ids[start:start+batch_size], "cpu", torch.float32)
        logits = student(images)
        correct += (logits.argmax(dim=-1) == targets).sum().item()
        per_row = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        if not torch.isfinite(per_row).all():
            raise FloatingPointError("Nonfinite MNIST development prediction")
        total_ce.extend(per_row.tolist())
    return {"accuracy": correct / len(ids), "correct": correct, "examples": len(ids),
            "cross_entropy_mean": math.fsum(total_ce) / len(ids),
            "development_ids_sha256": digest(ids)}


def training_only_calibration(inputs, teacher, registration, design, output):
    """One representative real training update, with no development access or model reuse."""
    calibration_path = output / "training-only-calibration.json"
    if calibration_path.exists():
        return read_json(calibration_path)
    seed = design["development_seeds"][0]
    trial = resolve_trial(design["trial_policy"], "calibration", "calibration", R1, 0, seed)
    begin, cpu = time.perf_counter(), time.process_time()
    schedule, audit = paired_schedule(inputs, registration, seed)
    student = initialized_student(registration["study_id"], seed)
    optimizer = torch.optim.Adam(student.parameters(), **ADAM)
    _, ids, draw = schedule[0]
    native = registration["native_training"]["vision"]
    with torch.no_grad():
        images, _ = inputs.data.batch(ids, "cpu", torch.float32)
        tap = student.forward_features(images)[1]
        bank = _bank(student, tap, ids, native["group_size"])
        pairs = torch.tensor(draw.quantum, dtype=torch.long)
    identity = relations.backend_identity_check(bank.values, pairs, native["n_qubits"])
    inner, inner_cpu = time.perf_counter(), time.process_time()
    result = one_update(student, teacher, optimizer, inputs.data, ids, draw, trial, registration, {})
    measured = time.perf_counter() - inner
    observed = {"representative_update": asdict(trial), "schedule_sha256": audit["hash"],
                "train_ids": ids, "backend_identity": identity, "losses": result,
                "update_wall_s": measured, "update_cpu_s": time.process_time() - inner_cpu,
                "observed_examples_per_s": len(ids) / measured,
                "projected_update_only_per_trial_wall_s": measured * native["updates"],
                "active_wall_s": time.perf_counter() - begin, "active_cpu_s": time.process_time() - cpu,
                "examples": len(ids), "development_scored": False}
    write_json(calibration_path, observed)
    return observed


def _training_progress(path):
    if not path.exists():
        return []
    import json
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_student(inputs, teacher, teacher_hash, trial, registration, output, remaining, runtime):
    """Restart the same trial and report all measured charges, including interrupted attempts."""
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "receipt.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    start, start_cpu = time.perf_counter(), time.process_time()
    history_path = output / "progress.jsonl"
    checkpoint = output / "student.latest.pt"
    history = _training_progress(history_path)
    last_history_wall = history[-1]["active_wall_s"] if history else 0.0
    last_history_cpu = history[-1]["active_cpu_s"] if history else 0.0
    step, status, error, dev = 0, "failed", None, None
    identity = {"job_id": trial.id, "trial": asdict(trial), "teacher_sha256": teacher_hash,
                "input_ids_sha256": inputs.provenance["id_hashes"], "registration_sha256": digest(registration)}
    setup_expected = output / "setup.json"

    def elapsed():
        return last_history_wall + time.perf_counter() - start

    def cpu_elapsed():
        return last_history_cpu + time.process_time() - start_cpu

    def checkpoint_payload(done):
        return {"identity": identity, "setup": setup, "step": done, "student": student.state_dict(),
                "optimizer": optimizer.state_dict(), "calibration": raw_fit, "fit_info": fit_info,
                "active_wall_s": elapsed(), "active_cpu_s": cpu_elapsed()}

    fit_info, setup = {}, {}
    try:
        schedule, audit = paired_schedule(inputs, registration, trial.seed)
        student = initialized_student(registration["study_id"], trial.seed)
        optimizer = torch.optim.Adam(student.parameters(), **ADAM)
        setup = {**identity, "architecture": student.architecture_id, "tap": student.feature_layer,
                 "feature_shape": list(student.feature_shape), "initialization_sha256": model_digest(student),
                 "schedule_sha256": audit["hash"], "seeds_epoch_zero": audit["seeds_epoch_zero"],
                 "parameters": sum(p.numel() for p in student.parameters()),
                 "optimizer": {**ADAM, "betas": list(ADAM["betas"])}}
        if setup_expected.exists() and read_json(setup_expected)["setup"] != setup:
            raise ValueError("Restart changed paired job identity, seed, tape or initialization")
        if not setup_expected.exists():
            write_json(setup_expected, {"setup": setup, "runtime": runtime, "paired_schedule": audit})
        raw_fit = {}
        if checkpoint.exists():
            saved = read_checkpoint(checkpoint)
            if saved["identity"] != identity or saved["setup"] != setup:
                raise ValueError("Cannot restart with distinct treatment, teacher, inputs or initialization")
            student.load_state_dict(saved["student"])
            optimizer.load_state_dict(saved["optimizer"])
            raw_fit, fit_info = saved["calibration"], saved["fit_info"]
            step = saved["step"]
            last_history_wall = max(saved["active_wall_s"], last_history_wall)
            last_history_cpu = max(saved["active_cpu_s"], last_history_cpu)
        elif relations.needs_fit(trial.family):
            fit_started, fit_cpu = time.perf_counter(), time.process_time()
            s, t, fit_info = calibration_rows(trial.family, teacher, student, inputs, registration)
            raw_fit = relations.calibrate(trial.family, s, t, registration["losses"], corpus=DATASET)
            fit_info.update({"active_wall_s": time.perf_counter() - fit_started,
                             "active_cpu_s": time.process_time() - fit_cpu,
                             "gamma": raw_fit.get("gamma"), "method": trial.family})
        fit = relations.fixed_transform(raw_fit, next(student.parameters()))
        training_start = elapsed()
        status = "censored"
        for done in range(step + 1, len(schedule) + 1):
            if elapsed() >= remaining:
                break
            _, ids, draw = schedule[done - 1]
            result = one_update(student, teacher, optimizer, inputs.data, ids, draw, trial, registration, fit)
            step = done
            save = trial.phase == "compute" or step in registration["resources"]["equal_trial_checkpoint_steps"]
            if save:
                save_checkpoint(checkpoint, checkpoint_payload(step))
            append_json(history_path, {"step": step, "checkpoint_written": save,
                                       "active_wall_s": elapsed(), "active_cpu_s": cpu_elapsed(),
                                       "examples": len(ids), "losses": result})
        training_stop = elapsed()
        if step == len(schedule) and elapsed() < remaining:
            dev = evaluate(student, inputs, registration["native_training"]["vision"]["student_batch"])
            status = "complete" if elapsed() <= remaining else "censored"
        end_model = model_digest(student)
    except Exception:
        import traceback
        error = traceback.format_exc()
        status = "failed"
        training_stop = elapsed()
        training_start = locals().get("training_start", 0.0)
        end_model = None
    receipt = {**identity, "status": status, "steps": step, "development": dev,
               "end_model_sha256": end_model, "active_wall_s": elapsed(), "active_cpu_s": cpu_elapsed(),
               "this_attempt_wall_s": time.perf_counter() - start,
               "interrupted_attempt_wall_s": last_history_wall,
               "current_attempt_model_wall_s": training_stop - training_start, "error": error,
               "fit_transform": fit_info, "runtime": runtime,
               "checkpoint_sha256": sha256(checkpoint) if checkpoint.exists() else None,
               "first_expected_pairs_sha256": setup.get("schedule_sha256")}
    if remaining != math.inf:
        receipt["starting_remaining_wall_s"] = max(0, remaining)
        receipt["overrun_wall_s"] = max(0, receipt["active_wall_s"] - remaining)
    write_json(receipt_path, receipt)
    return receipt
