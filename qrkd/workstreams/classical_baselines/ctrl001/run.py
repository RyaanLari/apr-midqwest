"""Replay the staged C03 control targets and gradients on real fit-only MNIST batches."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch

from qrkd.cli import sha256
from qrkd.comparative_design import digest, seed_for
from qrkd.comparative_vision import bind_cpu, initialized_student, read_json, write_json
from qrkd.comparative_vision_train import vision_loss
from qrkd.training import model_digest

from controls import CONTROL_NAMES, PairTape, fit_targets, gaussian_vector, target_for
from vision import (calibrate_teacher_bank, controlled_loss, independent_r1, load_real_teachers,
                    planned_fit_only, resolve_domain)


def vector_gradient(value, student):
    params = tuple(student.parameters())
    gradients = torch.autograd.grad(value, params, allow_unused=True, retain_graph=True)
    pieces = [torch.zeros_like(p).flatten() if g is None else g.detach().flatten()
              for p, g in zip(params, gradients)]
    return torch.cat(pieces)


def check_targets(control, state, fit, cfg):
    tape, target = state["tape"], state["target"]
    setting = cfg["mnist"]
    bank = state["target_feature_bank"]
    if control == "training_mean":
        expected = target.values.new_full(target.values.shape, fit.collapsed).double()
        if (target.values != target.values[0]).any():
            raise ValueError("The collapsed target changed across occurrences")
    elif control == "matched_gaussian":
        raw = target.metadata["raw_canonical_values"]
        by_support = dict(zip(tape.canonical_support, raw))
        expected = target.values.new_tensor([by_support[tuple(sorted(pair))] for pair in tape.indices]).double()
    else:
        expected = independent_r1(bank.values, target.source_order_indices, qubits=setting["n_qubits"],
                                  scale=setting["input_scale"])
    error = (target.values.double() - expected).abs().max().item()
    if error > cfg["runtime"]["control_target_fp32_vs_independent_fp64_tolerance"]:
        raise ArithmeticError(f"Independent control target check failed for {control}")
    if control == "permuted_item":
        p = target.metadata["item_permutation"]
        identity_map = dict(zip(tape.keys, (bank.keys[j] for j in p)))
        actual = tuple((bank.keys[i], bank.keys[j]) for i, j in target.source_order_indices)
        if (actual != tuple((identity_map[a], identity_map[b]) for a, b in tape.endpoints)
                or (len(tape.keys) > 1 and any(a == b for a, b in identity_map.items()))):
            raise ValueError("Teacher derangement did not preserve one assignment per entire typed item bank")
    for i, pair in enumerate(tape.indices):
        for j, other in enumerate(tape.indices[:i]):
            if sorted(pair) == sorted(other) and target.values[i] != target.values[j]:
                raise ValueError("Duplicate or reverse pair occurrence has a different assigned teacher target")
    return error


def covariance_probe(fit, bank_info, cfg):
    controls = cfg["controls"]["matched_gaussian"]
    probe = cfg["runtime"]
    stream = controls["seed_stream"]
    count = probe["variance_probe_draws"]
    draws = torch.stack([gaussian_vector(fit, stream_seed=seed_for(
        cfg["packet"], probe["variance_probe_seed"], stream, i)) for i in range(count)])
    fit_expected = fit.factor @ fit.factor.T
    observed = torch.cov(draws.T)
    std = fit_expected.diag().sqrt()
    varies = std > 0
    mean_error = ((draws.mean(0) - fit.mean).abs()[varies] / std[varies]).max().item()
    covariance_error = ((observed - fit_expected).norm()/fit_expected.norm()).item()
    source = torch.tensor(bank_info["true_canonical_vectors_fp64"], dtype=torch.float64)
    arithmetic_covariance = torch.cov(source.T)
    max_exact_zero_error = (draws[:, ~varies] - fit.mean[~varies]).abs().max().item()
    if (mean_error > probe["empirical_mean_standardized_max_abs"]
            or covariance_error > probe["empirical_covariance_frobenius_relative"]
            or max_exact_zero_error != 0
            or (fit.covariance-arithmetic_covariance).abs().max().item() > 1e-12):
        raise ArithmeticError("Recorded covariance generator failed its preregistered recovery bounds")
    constant = torch.full((5, source.shape[1]), 0.2, dtype=torch.float64)
    fixed = fit_targets(constant, constant[:, :4], items=fit.items,
                        eigen_floor=controls["covariance_eigen_zero_floor_fp64"])
    recovered = gaussian_vector(fixed, stream_seed=79)
    if torch.count_nonzero(fixed.covariance) or torch.count_nonzero(fixed.factor) or (
            recovered != constant[0]).any():
        raise ArithmeticError("Zero-rank training covariance did not give exact constant targets")
    return {"draws": count, "sampling_seed_namespace": probe["variance_probe_seed"],
            "standardized_max_abs_mean_error": mean_error, "covariance_frobenius_relative_error": covariance_error,
            "retained_covariance_rank": int(torch.count_nonzero(fit.eigenvalues)),
            "zero_variance_coordinates": int((~varies).sum()), "max_abs_deterministic_coordinate_error": max_exact_zero_error,
            "exact_constant_synthetic_case": True,
            "out_of_unit_interval_coordinates": int(((draws < 0) | (draws > 1)).sum()),
            "canonical_coordinates_drawn": draws.numel(), "fit_vs_factor_covariance_max_abs_error": (
                fit.covariance - fit_expected).abs().max().item()}


def actual_fixtures(inputs, tapes, teacher, random_teacher, registration, reference, fit, cfg):
    rows = []
    synthetic = None
    setting, runtime = cfg["mnist"], cfg["runtime"]
    for seed, (schedule, audit) in tapes.items():
        trial = replace(reference, seed=seed)
        student = initialized_student(registration["study_id"], seed)
        init = model_digest(student)
        for step in setting["backward_fixture_steps"]:
            epoch, ids, draw = schedule[step]
            if not set(ids) <= set(inputs.ids["train"]):
                raise ValueError("Fixture has an unregistered fit ID")
            images, labels = inputs.data.batch(ids, "cpu", torch.float32)
            total, terms = vision_loss(student, teacher, images, labels, ids, trial, registration, draw, {})
            baseline_gradients = {name: vector_gradient(value, student) for name, value in terms.items()}
            for method in CONTROL_NAMES:
                start, cpu = time.perf_counter(), time.process_time()
                changed_total, changed, state = controlled_loss(student, teacher, random_teacher, images, labels, ids,
                    trial, registration, draw, fit, cfg, control=method, seed=seed, step=step)
                forward_wall, forward_cpu = time.perf_counter()-start, time.process_time()-cpu
                gradients = {}
                for name, value in changed.items():
                    gradients[name] = vector_gradient(value, student)
                if any(not torch.isfinite(values).all() for values in gradients.values()):
                    raise ArithmeticError("Detected nonfinite controlled live student derivative")
                exact = {}
                for name in ("task", "output_kd"):
                    exact[name] = (gradients[name] - baseline_gradients[name]).abs().max().item()
                    if changed[name].item() != terms[name].item() or (
                            exact[name] > runtime["exact_control_kd_and_ce_grad_tolerance"]):
                        raise ValueError("An intervention changed task CE or true-teacher output KD")
                target_error = check_targets(method, state, fit, cfg)
                grad_norm = gradients["relation"].norm().item()
                if not grad_norm > runtime["gradient_liveness_floor"]:
                    raise ArithmeticError(f"Control relation failed student gradient liveness: {method}/{seed}/{step}")
                expected_total = ((1-trial.beta)*changed["task"].item() + trial.beta*changed["output_kd"].item()
                                  + trial.relation_coefficient*changed["relation"].item())
                weight_error = abs(changed_total.item() - expected_total)
                if weight_error > 1e-6:
                    raise ArithmeticError("The normal BASE objective does not apply the registered relation coefficient once")
                g_error = None
                if method == "true_teacher":
                    g_error = (gradients["relation"] - baseline_gradients["relation"]).abs().max().item()
                    if (g_error > runtime["original_relation_abs_tolerance"]
                            or abs(changed_total.item() - total.item()) > runtime["original_relation_abs_tolerance"]):
                        raise ValueError("Positive teacher hook did not replay the ordinary selected BASE relation")
                if any(p.grad is not None or p.requires_grad for mod in (teacher, random_teacher)
                       for p in mod.parameters()):
                    raise ValueError("Teacher acquired a gradient or active derivative parameter")
                tape, target = state["tape"], state["target"]
                if synthetic is None and method == "true_teacher":
                    repeated = PairTape(tape.keys, ((0, 1), (1, 0), (0, 1), (2, 2)))
                    bank = state["plain_true_bank"]
                    tested = {}
                    for name in ("permuted_item", "training_mean", "matched_gaussian"):
                        fake = target_for(name, repeated, bank, bank, fit, cfg, seed=seed, step=step)
                        if not torch.equal(fake.values[:3], fake.values[0].expand(3)):
                            raise ValueError("Shared item/coordinate value changed across duplicate occurrences")
                        tested[name] = fake.values.tolist()
                    synthetic = {"pair_indices": repeated.indices, "target_values": tested}
                rows.append({
                    "method": method, "seed": seed, "absolute_optimizer_step_before": step, "epoch": epoch,
                    "student_initialization_sha256": init, "base_training_schedule_sha256": audit["hash"], "fit_rows": ids,
                    "item_keys": [asdict(key) for key in tape.keys], "ordered_pair_indices": tape.indices,
                    "source_ordered_pair_indices": target.source_order_indices, "target_values": target.values.tolist(),
                    "target_variance_population": target.values.double().var(unbiased=False).item(),
                    "target_max_abs_independent_error": target_error, "student_relation_vjp_l2": grad_norm,
                    "ce_kd_max_abs_vjp_difference": exact, "true_hook_relation_vjp_max_abs_difference": g_error,
                    "weighted_objective": changed_total.item(), "weight_combination_abs_roundoff": weight_error,
                    "raw_losses": {name: term.item() for name, term in changed.items()},
                    "timing": {"one_native_objective_forward_wall_s": forward_wall,
                               "one_native_objective_forward_cpu_s": forward_cpu,
                               **{name: state[name] for name in ("combined_grouping_and_target_wall_s",
                               "combined_grouping_and_target_cpu_s", "extra_random_teacher_forward_wall_s",
                               "student_relation_wall_s")}},
                    "cost": {"student_model_forward": 1, "true_teacher_model_forward_for_KD": 1,
                             "student_relation_pairs": len(tape.indices),
                             "student_dense": state["student_dense"], **target.metadata},
                })
        if model_digest(student) != init:
            raise ValueError("Backward fixture changed its common initial student, despite no optimizer step")
    return rows, synthetic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--domain", choices=("mnist", "wikitext2"), default="mnist")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Supply an unused raw artifact directory")
    start, cpu = time.perf_counter(), time.process_time()
    started = datetime.now(timezone.utc).isoformat()
    config_path = ROOT / "configs/experiments/ctrl001_prep.json"
    cfg = read_json(config_path)
    runtime = bind_cpu(cfg["runtime"]["logical_cpu"])
    runtime.update({"interpreter": sys.executable, "args": sys.argv,
                    "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "file_sha256": {p.name: sha256(p) for p in HERE.glob("*.py")}})
    registration, validated, guard = resolve_domain(ROOT, args.project_root, cfg, args.domain)
    try:
        resolve_domain(ROOT, args.project_root, cfg, "wikitext2")
    except ValueError as error:
        if not str(error).startswith("WikiText-2 remains guarded"):
            raise
        guard["verified_no_wikitext_selection"] = str(error)
    else:
        raise ValueError("A staged language panel incorrectly enabled a C03 selection")

    inputs, tapes, exclude = planned_fit_only(args.project_root, registration, cfg)
    teacher, random_teacher, teachers = load_real_teachers(args.project_root, inputs, registration, cfg)
    fit, bank = calibrate_teacher_bank(inputs, teacher, registration, cfg, exclude)
    draws = covariance_probe(fit, bank, cfg)
    cases, duplicate_case = actual_fixtures(inputs, tapes, teacher, random_teacher, registration, validated, fit, cfg)

    args.output.mkdir(parents=True)
    write_json(args.output / "bank.json", {**bank, "calibration": {"collapsed": fit.collapsed,
               "mean": fit.mean.tolist(), "covariance": fit.covariance.tolist(), "factor": fit.factor.tolist(),
               "raw_eigenvalues": fit.raw_eigenvalues.tolist(), "eigenvalues": fit.eigenvalues.tolist(),
               "draw_check": draws}})
    write_json(args.output / "fixture-cases.json", {"actual_fit_only": cases, "duplicate_reverse_self": duplicate_case})
    output = {"started_utc": started, "ended_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime,
              "config_sha256": sha256(config_path), "inputs": inputs.provenance,
              "guard": guard, "teachers": teachers, "control_fixtures": len(cases),
              "optimizer_updates": 0, "development_score_count": 0, "protected_access": False,
              "fit_bank_sha256": sha256(args.output / "bank.json"),
              "fixture_cases_sha256": sha256(args.output / "fixture-cases.json"),
              "active_wall_s": time.perf_counter()-start, "active_cpu_s": time.process_time()-cpu}
    write_json(args.output / "receipt.json", output)
    print(json.dumps({"completed": len(cases), "models": teachers, "fit_rank": draws["retained_covariance_rank"],
                       "artifact_receipt_sha256": sha256(args.output / "receipt.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
