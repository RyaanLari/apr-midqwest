"""Optional eager, same-kernel R1 paths for preselected fit hidden rows."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PairPlan:
    student: tuple[torch.Tensor, torch.Tensor]
    teacher: tuple[torch.Tensor, torch.Tensor]
    rows: int
    occurrences: int
    device: torch.device


def prepare_pairs(student_keys, teacher_keys, ordered_pairs, device):
    """Bind each role's row order and keep every ordered pair occurrence."""
    s = {key: index for index, key in enumerate(student_keys)}
    t = {key: index for index, key in enumerate(teacher_keys)}
    if not s or len(s) != len(student_keys) or len(t) != len(teacher_keys) or s.keys() != t.keys():
        raise ValueError("Expected the same nonempty unique semantic key set on each role")
    pairs = tuple(ordered_pairs)
    if not pairs:
        raise ValueError("The R1 feature objective requires at least one ordered pair")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        raise ValueError("Use the explicit CUDA device of the hidden rows")
    try:
        s_index = [(s[a], s[b]) for a, b in pairs]
        t_index = [(t[a], t[b]) for a, b in pairs]
    except KeyError as exc:
        raise ValueError("Pair endpoint does not belong to the bound semantic key set") from exc
    student = torch.tensor(s_index, dtype=torch.long, device=device).t().contiguous()
    teacher = torch.tensor(t_index, dtype=torch.long, device=device).t().contiguous()
    return PairPlan(tuple(student.unbind()), tuple(teacher.unbind()), len(s), len(pairs), student.device)


def values(raw, columns, scale=1.0, *, grouping="wire"):
    """Live R1 fidelity from raw token rows for a device-bound plan."""
    if raw.ndim != 2 or not raw.shape[1] or raw.shape[1] % 32 or raw.dtype not in {torch.float32, torch.float64}:
        raise ValueError("Expected FP32 or FP64 raw rows with a positive width divisible by 32")
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Expected a finite nonnegative input scale")
    bins = raw.shape[1] // 32
    factor = scale / math.sqrt(32)
    left, right = columns
    if grouping == "wire":
        theta = raw.reshape(-1, 8, 4, bins).sum(dim=(1, 3)) * (factor / bins)
        difference = theta.index_select(0, left) - theta.index_select(0, right)
    elif grouping == "bins":
        means = raw.reshape(-1, 32, bins).mean(dim=-1) * factor
        difference = means.index_select(0, left) - means.index_select(0, right)
        difference = difference.reshape(-1, 8, 4).sum(dim=1)
    else:
        raise ValueError(f"Unknown grouping {grouping!r}")
    return torch.cos(0.5 * difference).square().prod(dim=-1)


def weighted_loss(student, teacher, plan, *, scale=1.0, weight=0.025, delta=1.0, grouping="wire"):
    """Weighted mean Huber preserving all pair occurrences and a detached teacher."""
    if any(raw.ndim != 2 or raw.shape[0] != plan.rows or raw.device != plan.device
           for raw in (student, teacher)) or student.dtype != teacher.dtype:
        raise ValueError("Hidden tensors differ from the bound shape, device or precision")
    live = values(student, plan.student, scale, grouping=grouping)
    fixed = values(teacher.detach(), plan.teacher, scale, grouping=grouping)
    return weight * F.huber_loss(live, fixed, reduction="mean", delta=delta)
