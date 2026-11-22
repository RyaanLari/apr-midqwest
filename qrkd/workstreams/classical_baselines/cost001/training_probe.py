"""CPU trace through accepted TRAIN-001 vision model and loss entry points."""

from contextlib import ExitStack
from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace
import time
from unittest.mock import patch

import torch

from qrkd import baselines, dense, features, mps, training, training_vision
from qrkd.training_io import load_vision, read_checkpoint
from qrkd.vision_models import build_vision_model

from reference import check_dense_metadata, identity, require


class Trace:
    def __init__(self):
        self.events = []

    def call(self, name, fn, *args, **kwargs):
        wall, cpu = time.perf_counter(), time.process_time()
        value = fn(*args, **kwargs)
        self.events.append({"stage": name, "wall_seconds": time.perf_counter() - wall,
                            "cpu_seconds": time.process_time() - cpu})
        return value

    def count(self, name):
        return sum(event["stage"] == name for event in self.events)


def tensor_bytes(value):
    return value.numel() * value.element_size()


class TeacherCache:
    """One frozen batch, view, draw and checkpoint. Values are simply host tensors."""

    def __init__(self):
        self.identity = None
        self.items = {}
        self.allocated_logical_payload = 0

    def bind(self, identity):
        invalidated = self.identity is not None and self.identity != identity
        if invalidated:
            self.items.clear()
            self.allocated_logical_payload = 0
        self.identity = identity
        return invalidated

    def get(self, trace, key, stage, build, copy):
        exists = trace.call("teacher_cache_lookup", lambda: key in self.items)
        if exists:
            return self.items[key]
        raw = trace.call(stage, build)
        stored, bytes_owned = trace.call("teacher_cache_materialization", copy, raw)
        self.items[key] = stored
        self.allocated_logical_payload += bytes_owned
        return stored


def forward_copy(value):
    detached = tuple(item.detach().clone() for item in value)
    return detached, sum(tensor_bytes(item) for item in detached)


def bank_copy(value):
    detached = value.values.detach().clone()
    return replace(value, values=detached), tensor_bytes(detached)


def pair_copy(value):
    detached = value.values.detach().clone()
    return dense.PairResult(detached, dict(value.metadata)), tensor_bytes(detached)


def cache_identity(images, labels, teacher_sha, selected):
    value = sha256()
    for tensor in (images, labels):
        array = tensor.detach().contiguous().numpy()
        value.update(str((array.dtype.str, array.shape)).encode())
        value.update(array.tobytes())
    step = selected["step"]
    # Payload bytes, model, order, view, pair schedule and coefficient/config
    # identities are all parts of this intentionally conservative batch key.
    return (teacher_sha, value.hexdigest(), tuple(step["ids"]), str(step["draw"]),
            str(selected["config"]["kernel"]), str(selected["config"]["sampling"]),
            "official_MNIST_train:fixed-unit-scale-v1")


def new_student(config):
    torch.manual_seed(config["seeds"]["student"])
    student = build_vision_model(config["dataset"], "student").train()
    optimizer = torch.optim.Adam(student.parameters(), lr=config["student_lr"], foreach=False)
    return student, optimizer


def native_profile(data, teacher, selected, teacher_sha, backend, cache=None):
    config, archived = selected["config"], selected["step"]
    trace = Trace()
    student, optimizer = trace.call("student_optimizer_initialization", new_student, config)
    device = torch.device("cpu")
    trace.call("synchronize_before", training_vision.synchronize, device)
    began = time.perf_counter()
    # The exact accepted draw is reused for a matched measurement, rather than
    # drawing a new batch. Tuple reconstruction still belongs to the step.
    ids, draw, options = trace.call("step_assemble", lambda: (
        tuple(archived["ids"]),
        training.Draw(**{key: tuple(map(tuple, value)) for key, value in archived["draw"].items()}),
        training.Relations(kernel=dense.KernelSpec(**config["kernel"]), temperature=config["temperature"],
                           huber_delta=config["huber_delta"], **config["sampling"]),
    ))
    images, labels = trace.call("batch_data_prep", data.batch, ids, device, torch.float32)
    if cache is not None:
        key = trace.call("teacher_cache_input_key", cache_identity, images, labels, teacher_sha, selected)
        invalidated = trace.call("teacher_cache_bind", cache.bind, key)
        require(not invalidated, "The benchmark's warm inputs changed")
    sf, tf, group = student.forward_features, teacher.forward_features, training.grouped_image_bank
    installed_metadata = []

    def teacher_forward(*args, **kwargs):
        invoke = lambda: tf(*args, **kwargs)
        if cache is None:
            return trace.call("teacher_model_forward", invoke)
        return cache.get(trace, ("forward",), "teacher_model_forward", invoke, forward_copy)

    def group_bank(spatial, *args, **kwargs):
        side = "student" if spatial.requires_grad else "teacher"
        name = f"{side}_feature_grouping"
        invoke = lambda: group(spatial, *args, **kwargs)
        if side == "student" or cache is None:
            return trace.call(name, invoke)
        return cache.get(trace, ("groups", kwargs["group_size"]), name, invoke, bank_copy)

    def kernel(bank, pairs, spec):
        side = "student" if bank.requires_grad else "teacher"
        name = f"{side}_kernel_forward"
        invoke = lambda: backend.pair_values(bank, pairs, spec)
        if side != "teacher" or cache is None:
            answer = trace.call(name, invoke)
        else:
            answer = cache.get(trace, ("pair_target",), name, invoke, pair_copy)
        installed_metadata.append({
            "side": side, "actual_feature_shape": list(bank.shape), "feature_payload_bytes": tensor_bytes(bank),
            "pair_payload_bytes": tensor_bytes(pairs), "output_payload_bytes": tensor_bytes(answer.values),
            "kernel_metadata": answer.metadata, "requires_grad": answer.values.requires_grad,
        })
        return answer

    with ExitStack() as stack:
        stack.enter_context(patch.object(student, "forward_features",
                                         side_effect=lambda *a, **k: trace.call("student_model_forward", sf, *a, **k)))
        stack.enter_context(patch.object(teacher, "forward_features", side_effect=teacher_forward))
        stack.enter_context(patch.object(training, "grouped_image_bank", side_effect=group_bank))
        stack.enter_context(patch.object(training, "dense", SimpleNamespace(pair_values=kernel)))
        for redirect in ("indexed_pairs", "pair_features"):
            fn = getattr(features, redirect)
            wrapper = lambda *a, fn=fn, name=redirect, **k: trace.call(f"pairs_{name}", fn, *a, **k)
            stack.enter_context(patch.object(features, redirect, side_effect=wrapper))
        for redirect in ("task_cross_entropy", "output_kd", "rkd_distance", "rkd_angle", "relation_loss"):
            fn = getattr(baselines, redirect)
            wrapper = lambda *a, fn=fn, name=redirect, **k: trace.call(f"loss_{name}", fn, *a, **k)
            stack.enter_context(patch.object(baselines, redirect, side_effect=wrapper))
        logits, terms, relation = training.vision_terms(
            student, teacher, images, labels, ids, dataset=config["dataset"], grid_id=student.grid_id,
            options=options, draw=draw, coefficients=config["weights"],
        )

    objective = trace.call("weighted_loss_combine", baselines.combine_losses, terms, config["weights"])
    require(objective.ndim == 0 and bool(torch.isfinite(objective)), "Objective is not a finite scalar")
    trace.call("optimizer_zero_grad", optimizer.zero_grad, set_to_none=True)
    trace.call("student_backward", objective.backward)

    def check_gradient():
        gradients = [parameter.grad for parameter in student.parameters()]
        require(all(item is not None and bool(torch.isfinite(item).all()) for item in gradients),
                "Missing or nonfinite gradient")
        return gradients

    gradients = trace.call("student_gradient_check", check_gradient)
    trace.call("optimizer_update", optimizer.step)
    trace.call("synchronize_after", training_vision.synchronize, device)

    def scalars():
        return {"objective": objective.detach().item(), "grad_norm": torch.cat(
            [item.flatten() for item in gradients],
        ).norm().item(), "terms": {name: tensor.detach().item() for name, tensor in terms.items()},
                "correct": int((logits.detach().argmax(dim=1) == labels).sum())}

    content = trace.call("step_metrics_scalar_materialization", scalars)
    elapsed = time.perf_counter() - began
    require(all(item.grad is None and not item.requires_grad for item in teacher.parameters()),
            "Teacher received a gradient")
    intermediate = {}
    for record in installed_metadata:
        side = record["side"]
        expected = check_dense_metadata(relation[f"{side}_indices"], record["kernel_metadata"])
        require(record["requires_grad"] == (side == "student"), "Kernel liveness differs")
        intermediate[side] = {**record, **expected}
    require(len(intermediate) == len(installed_metadata) == 2, "The two logical bank roles changed")
    warm = cache is not None and trace.count("teacher_model_forward") == 0
    for stage, count in {
        "student_model_forward": 1, "teacher_model_forward": int(not warm),
        "student_feature_grouping": 2, "teacher_feature_grouping": 0 if warm else 2,
        "student_kernel_forward": 1, "teacher_kernel_forward": int(not warm),
        "pairs_indexed_pairs": 1, "pairs_pair_features": 1, "student_backward": 1, "optimizer_update": 1,
        "synchronize_before": 1, "synchronize_after": 1,
    }.items():
        require(trace.count(stage) == count, f"Actual step call count disagrees for {stage}")
    if cache is not None:
        require(trace.count("teacher_cache_lookup") == 4
                and trace.count("teacher_cache_materialization") == (0 if warm else 4),
                "Cache request/materialization count diverged")
    source_image_bytes = len(ids) * data.images[0].numel() * data.images.element_size()
    result = {
        "wall_seconds_instrumented_step": elapsed, "events": trace.events, "loss_and_update_check": content,
        "device": "cpu", "batch_ids": list(ids), "draw": asdict(draw),
        "teacher_cache_mode": "uncached" if cache is None else "warm" if warm else "cold",
        "cache_logical_host_bytes": cache.allocated_logical_payload if cache is not None else 0,
        "intermediate_teacher_student": intermediate,
        "batch_logical_bytes": {
            "source_uint8_images": source_image_bytes, "normalised_fp32_images": tensor_bytes(images),
            "int64_labels": tensor_bytes(labels), "actual_gpu_transfer_bytes": 0,
        },
        "sync": {"requested_host_boundaries": 2, "actual_accelerator_synchronizations": 0},
        "gradient_tensor_bytes": sum(tensor_bytes(item) for item in gradients),
        "student_parameter_bytes": sum(tensor_bytes(item) for item in student.parameters()),
        "student_post_update_sha256": training.model_digest(student),
    }
    return result, training_vision.flatten(student.parameters())


def profile_suite(selected, vision_root, config):
    setup = Trace()
    data = setup.call("load_verified_mnist_train_files", load_vision, selected["config"]["dataset"], vision_root)
    teacher = setup.call("teacher_model_initialization", build_vision_model, selected["config"]["dataset"], "teacher")
    checkpoint = setup.call("teacher_checkpoint_read", read_checkpoint, selected["teacher"])
    require(checkpoint["role"] == "teacher" and checkpoint["architecture"] == training_vision.architecture(teacher),
            "Teacher checkpoint architecture mismatch")
    setup.call("teacher_checkpoint_load_into_model", teacher.load_state_dict, checkpoint["state"])
    setup.call("teacher_freeze", training.freeze_teacher, teacher)
    fingerprint = training.model_digest(teacher)
    require(checkpoint["fingerprint"] == fingerprint, "Teacher fingerprint mismatch")
    teacher_sha = identity(selected["teacher"])["sha256"]
    dense_run, initial = native_profile(data, teacher, selected, teacher_sha, dense)
    # This step is identical to accepted CPU step one, subject to the frozen dtype.
    source = selected["step"]
    require(dense_run["loss_and_update_check"]["objective"] == source["loss"]
            and dense_run["loss_and_update_check"]["terms"] == source["terms"],
            "CPU replay disagrees with the archived step-one objective")
    cache = TeacherCache()
    cold, cold_parameters = native_profile(data, teacher, selected, teacher_sha, dense, cache)
    require(torch.equal(initial, cold_parameters), "Cache materialization changed student update")
    warmed = []
    for _ in range(config["warm_replicates"]):
        warm, parameters = native_profile(data, teacher, selected, teacher_sha, dense, cache)
        require(torch.equal(initial, parameters), "Warm cache changed student update")
        require(warm["loss_and_update_check"] == dense_run["loss_and_update_check"],
                "Warm cache changed losses or gradient")
        warmed.append(warm)
    populated = len(cache.items)
    images, labels = data.batch(tuple(source["ids"]), torch.device("cpu"), torch.float32)
    require(cache_identity(images, labels, teacher_sha, selected) == cache.identity,
            "Same content and metadata no longer agree with the cache key")
    changed_batch = images.clone()
    changed_batch[0, 0, 0, 0] += 1 / 255
    changed_order = {**selected, "step": {**source, "ids": list(reversed(source["ids"]))}}
    changed_keys = {
        "changed_input_byte": cache_identity(changed_batch, labels, teacher_sha, selected),
        "changed_order": cache_identity(images, labels, teacher_sha, changed_order),
        "changed_teacher_identity": cache_identity(images, labels, "different teacher digest", selected),
    }
    controls = {name: value != cache.identity for name, value in changed_keys.items()}
    require(all(controls.values()), "Changed teacher, order or pixel failed to vary the cache key")
    changed = cache.bind(changed_keys["changed_input_byte"])
    require(changed and not cache.items and not cache.allocated_logical_payload,
            "Changed input identity did not invalidate teacher cache")

    mps_run, mps_parameters = native_profile(data, teacher, selected, teacher_sha, mps)
    error = (initial - mps_parameters).abs().max().item()
    loss_error = abs(mps_run["loss_and_update_check"]["objective"] - dense_run["loss_and_update_check"]["objective"])
    require(max(error, loss_error) <= config["tolerances"]["dense_mps_update_and_loss_atol"],
            "Matched exact MPS update or loss exceeded tolerance")
    require(training.model_digest(teacher) == fingerprint, "The fixed teacher changed")

    return {
        "setup_events": setup.events, "dataset": data.provenance, "teacher_checkpoint": identity(selected["teacher"]),
        "deterministic_same_batch": True, "accepted_cpu_first_step_loss_exactly_replayed": True,
        "retained_teacher_prep_steps": checkpoint["steps"], "teacher_parameter_count": sum(p.numel() for p in teacher.parameters()),
        "teacher_checkpoint_byte_size": selected["teacher"].stat().st_size, "teacher_fingerprint": fingerprint,
        "cpu_step_measurements": {"dense_uncached": dense_run, "dense_cold": cold, "dense_warm": warmed,
                                  "mps_uncached": mps_run},
        "cache_invalidated_control": changed, "changed_input_key_controls": controls, "cache_entries_evicted": populated,
        "dense_mps_max_parameter_update_abs_error": error, "dense_mps_objective_abs_error": loss_error,
        "payload_scope": "CPU local logical tensor payloads; wire and allocator traffic is not inferred",
        "new_checkpoint_and_dataset_serialization_in_step": False,
    }
