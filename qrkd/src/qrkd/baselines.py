"""Differentiable classical distillation references for BASE-001-v1.

Callers own row identity, padding removal for features, and tuple selection.
Only student arguments carry gradients through the loss functions.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F


_KERNELS = {"linear", "gram_row", "cosine", "rbf", "polynomial", "trig_r1"}
_TERMS = ("task", "output_kd", "rkd_distance", "rkd_angle", "relation")


@dataclass(frozen=True)
class KernelSpec:
    """A classical relation evaluated on an explicitly supplied ordered tuple list."""

    name: str
    gamma: float = 1.0
    offset: float = 1.0
    degree: int = 2
    n_qubits: int | None = None

    def __post_init__(self) -> None:
        if self.name not in _KERNELS:
            raise ValueError(f"Unknown kernel name: {self.name}")
        if self.name in {"rbf", "polynomial"}:
            _positive(self.gamma, "gamma")
        if self.name == "polynomial":
            if not math.isfinite(self.offset) or self.offset < 0:
                raise ValueError("Polynomial offset must be finite and nonnegative")
            if type(self.degree) is not int or self.degree < 1:
                raise ValueError("Polynomial degree must be a positive integer")
        if self.name == "trig_r1":
            if type(self.n_qubits) is not int or self.n_qubits < 1:
                raise ValueError("trig_r1 requires a positive integer n_qubits")


def _positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _prediction_rows(logits: Tensor, valid_mask: Tensor | None) -> Tensor:
    if logits.ndim < 1 or not logits.is_floating_point() or logits.shape[-1] == 0:
        raise ValueError("Logits must be floating point with a nonempty last axis")
    rows = logits.reshape(-1, logits.shape[-1])
    if valid_mask is None:
        return rows
    if (
        valid_mask.shape != logits.shape[:-1]
        or valid_mask.dtype != torch.bool
        or valid_mask.device != logits.device
    ):
        raise ValueError("Mask must be boolean and match the logits' leading shape and device")
    return rows[valid_mask.reshape(-1)]


def task_cross_entropy(
    student_logits: Tensor, labels: Tensor, valid_mask: Tensor | None = None,
) -> Tensor:
    """Hard-label CE mean over already aligned valid predictions, with no shift."""
    rows = _prediction_rows(student_logits, valid_mask)
    if (
        labels.shape != student_logits.shape[:-1]
        or labels.dtype != torch.long
        or labels.device != student_logits.device
    ):
        raise ValueError("Labels must be int64 and match the logits' leading shape and device")
    targets = labels.reshape(-1)
    if valid_mask is not None:
        targets = targets[valid_mask.reshape(-1)]
    if not rows.shape[0]:
        return rows.sum()
    # CE's default ignore_index would otherwise silently accept -100 in valid rows.
    if torch.any((targets < 0) | (targets >= rows.shape[-1])):
        raise ValueError("Every valid label must be a class index")
    return F.cross_entropy(rows, targets)


def output_kd(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    temperature: float,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Mean T² KL(teacher || student), using the same valid predictions on both sides."""
    _positive(temperature, "temperature")
    temperature_squared = temperature * temperature
    _positive(temperature_squared, "temperature squared")
    if teacher_logits.shape != student_logits.shape or teacher_logits.device != student_logits.device:
        raise ValueError("Teacher and student logits must share shape and device")
    student = _prediction_rows(student_logits, valid_mask)
    teacher = _prediction_rows(teacher_logits.detach(), valid_mask)
    if not student.shape[0]:
        return student.sum()
    student_log_prob = F.log_softmax(student / temperature, dim=-1)
    teacher_log_prob = F.log_softmax(teacher / temperature, dim=-1)
    return temperature_squared * F.kl_div(
        student_log_prob, teacher_log_prob, reduction="batchmean", log_target=True,
    )


def _tuple_rows(features: Tensor, indices: Tensor, arity: int) -> tuple[Tensor, ...]:
    if features.ndim != 2 or not features.is_floating_point() or features.shape[1] == 0:
        raise ValueError("Features must be floating point with shape [rows, positive width]")
    if (
        indices.ndim != 2
        or indices.shape[1] != arity
        or indices.dtype != torch.long
        or indices.device != features.device
    ):
        raise ValueError(f"Indices must have shape [tuples, {arity}], dtype int64, and the feature device")
    # index_select rejects negative indices, unlike advanced indexing.
    return tuple(features.index_select(0, column) for column in indices.unbind(dim=1))


def _matching_rows(student: Tensor, teacher: Tensor) -> None:
    if student.ndim != 2 or teacher.ndim != 2 or student.shape[0] != teacher.shape[0]:
        raise ValueError("Teacher and student must have matching feature row counts")


def _unit_vectors(vectors: Tensor) -> Tensor:
    if vectors.shape[-1] == 0:
        return vectors
    # Scale first to avoid underflow/overflow in the norm for nonzero vectors.
    scale = vectors.abs().amax(dim=-1, keepdim=True)
    nonzero = scale > 0
    scaled = vectors / torch.where(nonzero, scale, 1)
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return torch.where(nonzero, scaled / torch.where(nonzero, norm, 1), 0)


def kernel_values(features: Tensor, pairs: Tensor, spec: KernelSpec) -> Tensor:
    """Compute live relation values in the original pair order, including duplicates."""
    left, right = _tuple_rows(features, pairs, 2)
    if spec.name == "gram_row":
        rows = _unit_vectors(features @ features.T)
        return rows[pairs[:, 0], pairs[:, 1]]
    if spec.name == "cosine":
        return (_unit_vectors(left) * _unit_vectors(right)).sum(dim=-1)
    if spec.name == "rbf":
        return torch.exp(-spec.gamma * (left - right).square().sum(dim=-1))
    if spec.name == "trig_r1":
        qubits = spec.n_qubits
        if features.shape[1] % qubits:
            raise ValueError("trig_r1 requires feature width divisible by n_qubits")
        angles = (left - right).reshape(pairs.shape[0], features.shape[1] // qubits, qubits).sum(dim=1)
        return torch.cos(0.5 * angles).square().prod(dim=-1)
    dots = (left * right).sum(dim=-1)
    if spec.name == "polynomial":
        return (spec.gamma * dots + spec.offset).pow(spec.degree)
    return dots


def _fixed_weights(weights: Tensor | None, values: Tensor) -> Tensor | None:
    if weights is None:
        return None
    if (
        weights.shape != values.shape
        or weights.device != values.device
        or not weights.is_floating_point()
    ):
        raise ValueError("Relation weights must be floating point and match the value vector and device")
    fixed = weights.detach()
    if not torch.isfinite(fixed).all() or torch.any(fixed < 0):
        raise ValueError("Relation weights must be finite and nonnegative")
    if not fixed.numel():
        return fixed
    # The weighted mean is invariant to rescaling. Normalize before multiplication.
    maximum = fixed.max()
    return fixed / torch.where(maximum > 0, maximum, 1)


def _mean(values: Tensor, weights: Tensor | None) -> Tensor:
    if weights is None:
        return values.sum() / max(values.numel(), 1)
    denominator = weights.sum()
    return (weights * values).sum() / torch.where(denominator > 0, denominator, 1)


def _discrepancy(student: Tensor, teacher: Tensor, name: str, delta: float) -> Tensor:
    if name == "squared":
        return (student - teacher).square()
    if name == "huber":
        _positive(delta, "Huber delta")
        residual = student - teacher
        return F.huber_loss(residual, torch.zeros_like(residual), delta=delta, reduction="none")
    raise ValueError(f"Unknown relation discrepancy: {name}")


def kernel_loss(
    student: Tensor,
    teacher: Tensor,
    pairs: Tensor,
    spec: KernelSpec,
    *,
    weights: Tensor | None = None,
    discrepancy: str = "huber",
    delta: float = 1.0,
) -> Tensor:
    """Align same-identity kernel entries; teacher feature width may differ."""
    _matching_rows(student, teacher)
    return relation_loss(
        kernel_values(student, pairs, spec),
        kernel_values(teacher.detach(), pairs, spec),
        weights=weights,
        discrepancy=discrepancy,
        delta=delta,
    )


def relation_loss(
    student_values: Tensor,
    teacher_values: Tensor,
    *,
    weights: Tensor | None = None,
    discrepancy: str = "huber",
    delta: float = 1.0,
) -> Tensor:
    """Align already computed scalar relations with a detached target vector."""
    if (
        student_values.ndim != 1
        or teacher_values.shape != student_values.shape
        or teacher_values.device != student_values.device
        or not student_values.is_floating_point()
        or not teacher_values.is_floating_point()
    ):
        raise ValueError("Relations must be corresponding floating point vectors on the same device")
    fixed = _fixed_weights(weights, student_values)
    values = _discrepancy(student_values, teacher_values.detach(), discrepancy, delta)
    return _mean(values, fixed)


def _require_distinct(indices: Tensor) -> None:
    ordered = indices.sort(dim=1).values
    if torch.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError("RKD requires distinct row identities within each tuple")


def _normalized_distances(distances: Tensor, weights: Tensor | None) -> Tensor:
    mean = _mean(distances, weights)
    return torch.where(mean > 0, distances / torch.where(mean > 0, mean, 1), 0)


def rkd_distance(
    student: Tensor,
    teacher: Tensor,
    pairs: Tensor,
    *,
    weights: Tensor | None = None,
    delta: float = 1.0,
) -> Tensor:
    """Huber alignment of pair distances normalized by each side's selected mean."""
    _matching_rows(student, teacher)
    student_left, student_right = _tuple_rows(student, pairs, 2)
    teacher_left, teacher_right = _tuple_rows(teacher.detach(), pairs, 2)
    _require_distinct(pairs)
    student_distances = torch.linalg.vector_norm(student_left - student_right, dim=-1)
    teacher_distances = torch.linalg.vector_norm(teacher_left - teacher_right, dim=-1)
    fixed = _fixed_weights(weights, student_distances)
    student_values = _normalized_distances(student_distances, fixed)
    teacher_values = _normalized_distances(teacher_distances, fixed)
    return _mean(_discrepancy(student_values, teacher_values, "huber", delta), fixed)


def _angles(rows: tuple[Tensor, ...]) -> Tensor:
    left, center, right = rows
    return (_unit_vectors(left - center) * _unit_vectors(right - center)).sum(dim=-1)


def rkd_angle(
    student: Tensor,
    teacher: Tensor,
    triplets: Tensor,
    *,
    weights: Tensor | None = None,
    delta: float = 1.0,
) -> Tensor:
    """Huber alignment of angle cosines for (endpoint, center, endpoint) triplets."""
    _matching_rows(student, teacher)
    student_rows = _tuple_rows(student, triplets, 3)
    teacher_rows = _tuple_rows(teacher.detach(), triplets, 3)
    _require_distinct(triplets)
    return relation_loss(
        _angles(student_rows), _angles(teacher_rows), weights=weights, delta=delta,
    )


def combine_losses(terms: Mapping[str, Tensor], coefficients: Mapping[str, float]) -> Tensor:
    """Sum active scalar terms with exactly one application of each coefficient."""
    if (set(terms) | set(coefficients)) - set(_TERMS):
        raise ValueError(f"Loss keys must be drawn from {_TERMS}")
    weighted_terms = []
    for name in _TERMS:
        coefficient = coefficients.get(name, 0.0)
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError(f"{name} coefficient must be finite and nonnegative")
        if coefficient == 0:
            continue
        if name not in terms or terms[name].ndim != 0:
            raise ValueError(f"Active coefficient requires scalar loss term: {name}")
        weighted_terms.append(coefficient * terms[name])
    if not weighted_terms:
        raise ValueError("At least one loss coefficient must be positive")
    return sum(weighted_terms)
