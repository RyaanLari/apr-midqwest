"""Factor-level geometry for live, semantically matched MNIST relation losses."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
import math
import random

import torch
from torch.nn import functional as F

from . import baselines, dense


@dataclass(frozen=True)
class Geometry:
    layer: str = "relu3"
    pooling: str = "native4x4"
    normalization: str = "none"
    group_size: int = 4
    pair_count: int = 8
    input_scale: float = 1.0
    coordinate_denominator: float = math.sqrt(192)
    loss_weight: float = 0.1
    correspondence: str = "matched"

    def __post_init__(self):
        if self.layer not in ("down4", "relu3"):
            raise ValueError("Unregistered model tap.")
        if self.pooling not in ("native4x4", "mean2x2") or self.normalization not in ("none", "row_l2"):
            raise ValueError("Unregistered pooling or normalization.")
        if self.correspondence not in ("matched", "permuted"):
            raise ValueError("Unregistered endpoint correspondence.")
        if type(self.group_size) is not int or self.group_size < 1 or type(self.pair_count) is not int or self.pair_count < 1:
            raise ValueError("Group size and pair count must be positive integers.")
        if any(not math.isfinite(v) or v <= 0 for v in (self.input_scale, self.coordinate_denominator, self.loss_weight)):
            raise ValueError("Positive finite input scale and relation weight are required.")


def variants(base):
    """Return one-factor perturbations and an explicitly unrelational anchor."""
    return {
        "base": base,
        "layer": replace(base, layer="down4" if base.layer == "relu3" else "relu3"),
        "pooling": replace(base, pooling="mean2x2" if base.pooling == "native4x4" else "native4x4"),
        "normalization": replace(base, normalization="row_l2" if base.normalization == "none" else "none"),
        "pair_count": replace(base, pair_count=4 if base.pair_count == 16 else 16),
        "loss_weight": replace(base, loss_weight=0.1 if base.loss_weight == 0.025 else 0.025),
        "input_scale": replace(base, input_scale=1 if base.input_scale == 2 else 2),
        "correspondence": replace(base, correspondence="permuted"),
        "kd_anchor": None,
    }


def forward_taps(model, images):
    """Use the accepted model forward while observing its earlier native grid."""
    saved = {}

    def observe(_module, _inputs, output):
        saved["down4"] = output

    with model.trunk.down4.register_forward_hook(observe):
        logits, late = model.forward_features(images)
    saved["relu3"] = late
    return logits, saved


def fixed_draw(groups, seed):
    if groups < 2:
        raise ValueError("A whole-group shuffle requires at least two groups.")
    generator = random.Random(seed)
    pairs = list(product(range(groups), repeat=2))
    chosen = generator.sample(pairs, min(8, len(pairs)))
    pairs = chosen + [p for p in pairs if p not in chosen]
    cycle = list(range(groups))
    generator.shuffle(cycle)
    permutation = [0] * groups
    for left, right in zip(cycle, cycle[1:] + cycle[:1]):
        permutation[left] = right
    return tuple(pairs), tuple(permutation)


def vectors(values, geometry):
    if values.ndim != 4 or values.shape[-2:] != (4, 4) or len(values) % geometry.group_size:
        raise ValueError("Geometry requires aligned 4x4 NCHW taps and complete groups.")
    grouped = values.reshape(-1, geometry.group_size, *values.shape[1:]).mean(1)
    if geometry.pooling == "mean2x2":
        grouped = F.avg_pool2d(grouped, kernel_size=2, stride=2)
    rows = grouped.flatten(1)
    if geometry.normalization == "row_l2":
        rows = F.normalize(rows, dim=1, eps=1e-12)
    return (geometry.input_scale / geometry.coordinate_denominator) * rows


def relation(student, teacher, geometry, pairs, permutation):
    x = vectors(student, geometry)
    y = vectors(teacher.detach(), geometry)
    if len(x) != len(y) or geometry.pair_count > len(pairs):
        raise ValueError("Group alignment or pair draw differs from the registered geometry.")
    row_pairs = pairs[:geometry.pair_count]
    ids_s = torch.tensor(row_pairs, dtype=torch.long, device=x.device)
    if geometry.correspondence == "permuted":
        if len(permutation) != len(y) or set(permutation) != set(range(len(y))) or any(i == j for i, j in enumerate(permutation)):
            raise ValueError("Permutation control requires one fixed whole-group derangement.")
        ids_t = torch.tensor([(permutation[a], permutation[b]) for a, b in row_pairs], dtype=torch.long, device=y.device)
    else:
        ids_t = ids_s
    spec = dense.KernelSpec(4, 1, "fidelity")
    k_s = dense.pair_values(x, ids_s, spec).values
    k_t = dense.pair_values(y, ids_t, spec).values
    return baselines.relation_loss(k_s, k_t), k_s, k_t, (x.shape[1], y.shape[1])


def kd_loss(student_logits, teacher_logits, labels):
    ce = baselines.task_cross_entropy(student_logits, labels)
    kd = baselines.output_kd(student_logits, teacher_logits, temperature=2.0)
    return 0.5 * ce + 0.5 * kd, ce, kd


def diagnostics(student, teacher, task_gradient, geometry, pairs, permutation):
    live = student.detach().clone().requires_grad_()
    raw, ks, kt, widths = relation(live, teacher, geometry, pairs, permutation)
    weighted = geometry.loss_weight * raw
    gradient, = torch.autograd.grad(weighted, live)
    a = float(gradient.norm())
    b = float(task_gradient.norm())
    off = [i for i, (left, right) in enumerate(pairs[:geometry.pair_count]) if left != right]
    with torch.no_grad():
        return {
            "raw_relation_loss": float(raw), "weighted_relation_loss": float(weighted),
            "relation_gradient_norm": a, "kd_task_gradient_norm": b,
            "gradient_norm_ratio": a / b if b > 0 else None,
            "gradient_cosine": float((gradient * task_gradient).sum()) / (a * b) if a > 0 and b > 0 else None,
            "student_feature_width": widths[0], "teacher_feature_width": widths[1],
            "student_nonself_kernels": ks[off].tolist(), "teacher_nonself_kernels": kt[off].tolist(),
            "nonself_pair_count": len(off), "self_pair_count": geometry.pair_count-len(off),
        }
