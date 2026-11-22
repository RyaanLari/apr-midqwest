"""Shared optimization inputs, semantic tuple losses and resumable batch ordering."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random

import torch

from . import baselines, dense, features, language_eval


@dataclass(frozen=True)
class Relations:
    group_size: int
    quantum_pairs: int
    rkd_pairs: int
    rkd_triplets: int
    kernel: dense.KernelSpec
    temperature: float
    huber_delta: float

    def __post_init__(self):
        for name in ("group_size", "quantum_pairs", "rkd_pairs", "rkd_triplets"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class Draw:
    quantum: tuple[tuple[int, int], ...]
    distance: tuple[tuple[int, int], ...]
    angle: tuple[tuple[int, int, int], ...]


def _distinct_rows(size, arity, count, randomizer):
    ranks = randomizer.sample(range(math.perm(size, arity)), count)
    values = []
    for rank in ranks:
        pool = list(range(size))
        row = []
        for position in range(arity):
            tail = math.perm(size - position - 1, arity - position - 1)
            choice, rank = divmod(rank, tail)
            row.append(pool.pop(choice))
        values.append(tuple(row))
    return tuple(values)


def draw_relations(size, options, randomizer):
    """Draw all tuple streams independent of active coefficients for matched controls."""
    if size % options.group_size:
        raise ValueError("Training batches must partition into complete relation groups.")
    group_count = size // options.group_size
    return Draw(
        tuple(divmod(rank, group_count) for rank in randomizer.sample(range(group_count**2), options.quantum_pairs)),
        _distinct_rows(size, 2, options.rkd_pairs, randomizer),
        _distinct_rows(size, 3, options.rkd_triplets, randomizer),
    )


def grouped_image_bank(spatial, example_ids, *, dataset, layer, grid_id, group_size):
    keys = tuple(features.ImageKey(f"{dataset}/train/{i}", "fixed-unit-scale-v1") for i in example_ids)
    if group_size < 1 or len(keys) % group_size:
        raise ValueError("Declared groups must partition the image batch.")
    groups = tuple(keys[i : i + group_size] for i in range(0, len(keys), group_size))
    return features.image_features(spatial, keys, groups, layer=layer, grid_id=grid_id)


def freeze_teacher(model):
    """Discard supervised-training gradients at the start of student distillation."""
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()


def vision_terms(
    student, teacher, images, labels, example_ids, *, dataset, grid_id, options, draw, coefficients,
):
    """Compute active losses once from one paired forward, with fixed teacher targets."""
    auxiliary = any(coefficients.get(name, 0) for name in ("output_kd", "rkd_distance", "rkd_angle", "relation"))
    spatial = any(coefficients.get(name, 0) for name in ("rkd_distance", "rkd_angle", "relation"))
    logits_s, h_s = student.forward_features(images) if spatial else (student(images), None)
    if auxiliary:
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise ValueError("Teacher must be frozen and in evaluation mode.")
        with torch.no_grad():
            logits_t, h_t = teacher.forward_features(images) if spatial else (teacher(images), None)
    terms = {}
    metadata = {}
    if coefficients.get("task", 0):
        terms["task"] = baselines.task_cross_entropy(logits_s, labels)
    if coefficients.get("output_kd", 0):
        terms["output_kd"] = baselines.output_kd(logits_s, logits_t, temperature=options.temperature)

    if coefficients.get("rkd_distance", 0) or coefficients.get("rkd_angle", 0):
        s = grouped_image_bank(h_s, example_ids, dataset=dataset, layer=student.feature_layer, grid_id=grid_id, group_size=1)
        t = grouped_image_bank(h_t, example_ids, dataset=dataset, layer=teacher.feature_layer, grid_id=grid_id, group_size=1)
        if s.keys != t.keys:
            raise ValueError("Sample-level RKD banks must use identical aligned image keys.")
        for name, rows, fn in (("rkd_distance", draw.distance, baselines.rkd_distance),
                               ("rkd_angle", draw.angle, baselines.rkd_angle)):
            if coefficients.get(name, 0):
                indices = torch.tensor(rows, dtype=torch.long, device=images.device)
                terms[name] = fn(s.values, t.values.detach(), indices, delta=options.huber_delta)
    if coefficients.get("relation", 0):
        s = grouped_image_bank(h_s, example_ids, dataset=dataset, layer=student.feature_layer,
                               grid_id=grid_id, group_size=options.group_size)
        t = grouped_image_bank(h_t, example_ids, dataset=dataset, layer=teacher.feature_layer,
                               grid_id=grid_id, group_size=options.group_size)
        selected = features.indexed_pairs(s.keys, draw.quantum)
        matched = features.pair_features(t, s, selected)
        left = dense.pair_values(s.values, matched.student_indices, options.kernel)
        right = dense.pair_values(t.values.detach(), matched.teacher_indices, options.kernel)
        if torch.is_grad_enabled() and (not left.values.requires_grad or right.values.requires_grad):
            raise RuntimeError("Expected a live student relation and detached teacher target.")
        terms["relation"] = baselines.relation_loss(left.values, right.values, delta=options.huber_delta)
        metadata = {"student": left.metadata, "teacher": right.metadata,
                    "student_indices": matched.student_indices.tolist(), "teacher_indices": matched.teacher_indices.tolist()}
    return logits_s, terms, metadata


class BatchOrder:
    """Permute a frozen train ID list each epoch; record the generator and cursor."""

    def __init__(self, ids, batch_size, seed):
        if batch_size < 1 or len(ids) < batch_size or len(ids) != len(set(ids)):
            raise ValueError("Batch order requires unique example IDs and at least one complete batch.")
        self.ids = tuple(ids)
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.cursor = 0
        self.epoch = 0

    def next(self):
        if self.cursor + self.batch_size > len(self.order):
            self.order = torch.randperm(len(self.ids), generator=self.generator)
            self.cursor = 0
            self.epoch += 1
        selected = self.order[self.cursor : self.cursor + self.batch_size].tolist()
        self.cursor += self.batch_size
        return tuple(self.ids[index] for index in selected)

    def state_dict(self):
        return {"order": self.order, "cursor": self.cursor, "epoch": self.epoch, "generator": self.generator.get_state()}

    def load_state_dict(self, state):
        n = len(self.ids)
        order = state["order"]
        cursor = state["cursor"]
        complete = order.numel() == n and torch.equal(order.sort().values, torch.arange(n))
        empty = order.numel() == 0 and cursor == 0 and state["epoch"] == 0
        if not (empty or complete) or not 0 <= cursor <= n or cursor % self.batch_size:
            raise ValueError("Invalid saved batch order or cursor.")
        self.order = order
        self.cursor = cursor
        self.epoch = state["epoch"]
        self.generator.set_state(state["generator"])


def rng_state(device, pair_rng):
    return {
        "python": random.getstate(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "pairs": pair_rng.getstate(),
    }


def restore_rng(state, device, pair_rng):
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)
    pair_rng.setstate(state["pairs"])


def model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name};{array.dtype.str};{array.shape}\n".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def evaluate_language_logits(plan, indexed_logits, vocabulary_size):
    """Evaluate indexed unshifted row logits with the accepted SPEC-002 reference."""
    remaining = set(range(len(plan.rows)))

    def batches():
        for index, logits in indexed_logits:
            if index not in remaining:
                raise ValueError(f"Repeated or unknown evaluation row: {index}")
            remaining.remove(index)
            if isinstance(logits, torch.Tensor):
                logits = logits.detach().cpu().tolist()
            yield language_eval.score_row(plan.rows[index], logits, vocabulary_size)
        if remaining:
            raise ValueError(f"Missing evaluation rows: {len(remaining)}")

    return language_eval.summarize(batches(), plan.expected_targets)
