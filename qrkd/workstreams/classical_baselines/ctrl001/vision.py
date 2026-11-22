"""MNIST adapter for the C03 targets and staged BASE provenance."""

from dataclasses import asdict
import math
from pathlib import Path
import random
import time

import torch

from qrkd import baselines, dense
from qrkd.cli import sha256
from qrkd.comparative_design import digest, resolve_trial, seed_for, training_batches
from qrkd.comparative_vision import load_prepared_teacher, official_train_inputs, read_json
from qrkd.comparative_vision_train import paired_schedule, vision_loss
from qrkd.training import Relations, draw_relations, freeze_teacher, grouped_image_bank, model_digest
from qrkd.vision_models import build_vision_model

from controls import PairTape, canonical_teacher_vector, fit_targets, student_relation_values, target_for


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Reviewed input SHA-256 mismatch: {path.name}")
    return read_json(path)


def resolve_domain(root, project, cfg, domain):
    binding = cfg["review"]
    review = checked(root / binding["path"], binding["sha256"])
    if (review["review_id"] != binding["review_id"] or review["decision"] != binding["decision"]
            or review["target"] != {"kind": "task", "id": "BASE-002"}
            or review["producer_id"] == review["reviewer_id"]):
        raise ValueError("The independent BASE review did not authorize this staged preparation")
    protected = {record["path"]: record["sha256"] for record in review["evidence"]}
    w2_source = binding["wikitext_staged_evidence"]
    checked(root / w2_source, protected[w2_source])
    if domain == "wikitext2":
        raise ValueError("WikiText-2 remains guarded until complete independently reviewed equal-trial C01 selection")
    if domain != "mnist":
        raise ValueError("No reviewed C03 selector for this domain")
    vision_review = binding["mnist_independent_metrics"]
    checked(root / vision_review, protected[vision_review])
    base_meta = cfg["base_registration"]
    registration = checked(root / base_meta["path"], base_meta["sha256"])
    if protected[base_meta["path"]] != base_meta["sha256"]:
        raise ValueError("Registered BASE objective differs from independently reviewed source")
    base_index = binding["base_full_index_path"]
    checked(root / base_index, protected[base_index])
    setting = cfg["mnist"]
    raw = setting["base_raw"]
    manifest_rel = raw + "/retained-artifacts.sha256.json"
    marker = checked(project / manifest_rel, setting["retained_file_manifest_sha256"])
    if protected[manifest_rel] != setting["retained_file_manifest_sha256"]:
        raise ValueError("Canonical staged BASE artifacts differ from reviewed custody")
    relative = "complete-trial-audit.json"
    if marker["files"][relative]["sha256"] != setting["equal_trial_audit_sha256"]:
        raise ValueError("The BASE equal-trial selector is missing from reviewed custody")
    audit = checked(project / raw / relative, setting["equal_trial_audit_sha256"])
    arms = audit["comparisons"]["C01"]["matched_cells"]
    selected = [arm["selected_registered_configuration"] for arm in arms if arm["scope"] == "R1"]
    if (audit["statuses"] != {"complete": 160} or len(selected) != 1 or not selected[0]["eligible"]
            or selected[0]["family"] != setting["selected_family"] or selected[0]["slot"] != setting["slot"]
            or audit["teacher_sha256"] != setting["teacher_tensor_sha256"] or not audit["development_only"]):
        raise ValueError("Staged BASE archive does not establish the selected equal-trial R1 recipe")
    design = read_json(root / registration["design_path"])
    if design["development_seeds"] != setting["development_seeds"]:
        raise ValueError("C03 prep seeds do not match the staged BASE paired seeds")
    trial = resolve_trial(design["trial_policy"], "trial", "development", setting["selected_family"],
                          setting["slot"], setting["development_seeds"][0])
    if (trial.temperature, trial.beta, trial.relation_coefficient, trial.scale) != (
            setting["T"], setting["beta"], setting["relation_weight"], setting["input_scale"]):
        raise ValueError("C03 target changes the reviewed equal-trial BASE objective")
    native = registration["native_training"]["vision"]
    if (native["student_batch"] // native["group_size"] != setting["relation_items_per_batch"]
            or native["n_qubits"] != setting["n_qubits"]):
        raise ValueError("BASE vision layout differs from registered C03 control layout")
    result = {"review_sha256": binding["sha256"], "review_id": review["review_id"], "selected": selected[0],
              "reviewed_mnist_sha256": protected[vision_review], "wikitext_staged_sha256": protected[w2_source],
              "wikitext_status": cfg["wikitext2"]["status"], "base_registration_sha256": base_meta["sha256"]}
    return registration, trial, result


def load_real_teachers(project, inputs, registration, cfg):
    descriptor = cfg["mnist"]
    path = project / descriptor["teacher"]
    if sha256(path) != descriptor["teacher_archive_sha256"]:
        raise ValueError("Canonical comparative teacher archive changed")
    genuine, receipt = load_prepared_teacher(path, inputs, registration)
    if receipt["model_sha256"] != descriptor["teacher_tensor_sha256"] or not receipt["fit_only"]:
        raise ValueError("Comparative teacher is not the selected fit-only source")
    choice = cfg["controls"]["fixed_random_teacher"]
    random_seed = seed_for(cfg["packet"], choice["fixed_seed_namespace"], choice["seed_stream"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(random_seed)
        control = build_vision_model("mnist", "teacher")
    freeze_teacher(control)
    def identity(model):
        return {"architecture": model.architecture_id, "tensor_sha256": model_digest(model),
                "native_feature_layer": model.feature_layer, "feature_shape": list(model.feature_shape),
                "parameters": sum(p.numel() for p in model.parameters())}
    actual, random_record = identity(genuine), identity(control)
    if (actual["tensor_sha256"] == random_record["tensor_sha256"] or
            (actual["architecture"], actual["feature_shape"], actual["parameters"]) !=
            (random_record["architecture"], random_record["feature_shape"], random_record["parameters"])):
        raise ValueError("The random relation teacher must be an independent initialization of the same architecture")
    return genuine, control, {"genuine": actual, "random": {"seed": random_seed, **random_record}}


def grouped(model, activations, images, registration):
    group = registration["native_training"]["vision"]["group_size"]
    return grouped_image_bank(activations, images, dataset="mnist", layer=model.feature_layer,
                              grid_id=model.grid_id, group_size=group)


def planned_fit_only(project, registration, cfg):
    inputs = official_train_inputs(project / "data/vision",
                                   project / "artifacts/proto001-group-ledger-v1/vision")
    tapes = {seed: paired_schedule(inputs, registration, seed) for seed in cfg["mnist"]["development_seeds"]}
    requested = set(cfg["mnist"]["backward_fixture_steps"])
    held_out_from_bank = {identifier for schedule, _ in tapes.values()
                          for index, (_, ids, _) in enumerate(schedule) if index in requested for identifier in ids}
    return inputs, tapes, held_out_from_bank


@torch.no_grad()
def calibrate_teacher_bank(inputs, teacher, registration, cfg, exclude):
    native, setting = registration["native_training"]["vision"], cfg["mnist"]
    seed = setting["calibration_seed"]
    eligible = set(inputs.ids["train"]) - exclude
    tape = training_batches(eligible, study=cfg["packet"], seed=seed,
                            batch_size=native["student_batch"], steps=setting["calibration_batches"])
    options = Relations(native["group_size"], native["dense_pairs"], native["rkd_pairs"], native["rkd_triplets"],
                        dense.KernelSpec(setting["n_qubits"]), setting["T"], registration["losses"]["huber_delta"])
    randomizer = random.Random(seed_for(cfg["packet"], seed, "independent-fit-bank-tuples"))
    bank, draws, records = [], [], []
    start, cpu = time.perf_counter(), time.process_time()
    forward_wall, relation_wall = 0.0, 0.0
    for epoch, ids in tape:
        if not set(ids) <= eligible:
            raise ValueError("Calibration crossed the frozen disjoint train-only bank")
        images, _ = inputs.data.batch(ids, "cpu", torch.float32)
        before = time.perf_counter()
        _, tap = teacher.forward_features(images)
        forward_wall += time.perf_counter() - before
        tensor = grouped(teacher, tap, ids, registration)
        draw = draw_relations(len(ids), options, randomizer)
        pairs = PairTape(tuple(tensor.keys), draw.quantum)
        before = time.perf_counter()
        canonical, gap = canonical_teacher_vector(tensor, pairs, setting)
        relation_wall += time.perf_counter() - before
        bank.append(canonical)
        draws.append(canonical[list(pairs.project())])
        records.append({"epoch": epoch, "fit_ids": ids, "ordered_pair_indices": pairs.indices,
                        "typed_keys": [asdict(key) for key in pairs.keys],
                        "self_fidelity_max_abs_roundoff_before_exact_fix": gap})
    data, requested = torch.stack(bank), torch.stack(draws)
    fit = fit_targets(data, requested, items=setting["relation_items_per_batch"],
                      eigen_floor=cfg["controls"]["matched_gaussian"]["covariance_eigen_zero_floor_fp64"])
    info = {"records": records, "fit_tape_sha256": digest(records), "calibration_seed": seed,
            "excluded_fixture_fit_ids_sha256": digest(sorted(exclude)),
            "teacher_forward_count": len(data), "teacher_model_examples": sum(len(item["fit_ids"]) for item in records),
            "teacher_unique_kernel_coordinates": data.numel(), "registered_ordered_pair_occurrences": requested.numel(),
            "teacher_forward_wall_s": forward_wall, "teacher_relation_wall_s": relation_wall,
            "active_wall_s": time.perf_counter()-start, "active_cpu_s": time.process_time()-cpu,
            "true_canonical_vectors_fp64": data.tolist(), "ordered_occurrences_fp64": requested.tolist()}
    return fit, info


def controlled_loss(student, teacher, random_teacher, images, labels, ids, trial, registration,
                    draw, fit, cfg, *, control, seed, step):
    """Normal BASE loss, replacing exactly one detached relation target vector."""
    state = {}

    def override(tap_s, tap_t, example_ids, expected_draw, active_trial):
        if (active_trial.family != "dense_fidelity_r1" or active_trial.scale != cfg["mnist"]["input_scale"]
                or list(example_ids) != list(ids) or expected_draw != draw):
            raise ValueError("The control hook changed the baseline geometry or paired tape")
        started, cpu = time.perf_counter(), time.process_time()
        student_bank = grouped(student, tap_s, ids, registration)
        true_bank = grouped(teacher, tap_t, ids, registration)
        tape = PairTape(tuple(student_bank.keys), draw.quantum)
        random_time = 0.0
        relation_bank = true_bank
        if control == "fixed_random_teacher":
            if random_teacher.training or any(p.requires_grad for p in random_teacher.parameters()):
                raise ValueError("Expected a frozen random relation teacher")
            before = time.perf_counter()
            with torch.no_grad():
                _, rand_tap = random_teacher.forward_features(images)
            random_time = time.perf_counter() - before
            relation_bank = grouped(random_teacher, rand_tap, ids, registration)
        target = target_for(control, tape, true_bank, relation_bank, fit, cfg, seed=seed, step=step)
        construction = time.perf_counter() - started
        target_cpu = time.process_time() - cpu
        s_time = time.perf_counter()
        result = student_relation_values(student_bank, tape, cfg["mnist"])
        s_time = time.perf_counter() - s_time
        state.update({"tape": tape, "target": target, "plain_true_bank": true_bank,
                      "target_feature_bank": relation_bank, "student_dense": result.metadata,
                      "combined_grouping_and_target_wall_s": construction, "combined_grouping_and_target_cpu_s": target_cpu,
                      "extra_random_teacher_forward_wall_s": random_time, "student_relation_wall_s": s_time})
        return baselines.relation_loss(result.values, target.values, delta=registration["losses"]["huber_delta"])

    objective, terms = vision_loss(student, teacher, images, labels, ids, trial, registration, draw, {},
                                  relation_override=override)
    return objective, terms, state


@torch.no_grad()
def independent_r1(values, indices, *, qubits, scale):
    angles = values.double().view(len(values), -1, qubits).sum(1) * (scale / math.sqrt(values.shape[1]))
    return torch.stack([torch.cos((angles[a] - angles[b]) / 2).square().prod() for a, b in indices])
