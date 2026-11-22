"""Geometry-matched radial alternative to the native four-wire trig relation.

Input rows are native token_binmean32_v1 output, before intrinsic normalization.
The loss returns the raw pair-mean Huber term, so the caller applies lambda once.
"""
import torch

from qrkd import baselines
from qrkd.comparative_relations import prepare_rows

BINS = 32
WIRES = 4
GAMMA = 0.25


def angle_differences(bin_rows, pairs):
    if bin_rows.ndim != 2 or bin_rows.shape[1] != BINS or not bin_rows.is_floating_point():
        raise ValueError("Expected last-layer token rows after native contiguous 32-bin means")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long or pairs.device != bin_rows.device:
        raise ValueError("Expected ordered [pair,2] int64 indices on the same device")
    rows = prepare_rows(bin_rows, 1.0)
    left, right = (rows.index_select(0, x) for x in pairs.unbind(dim=1))
    return (left-right).reshape(len(pairs), BINS//WIRES, WIRES).sum(dim=1)


def pair_values(bin_rows, pairs):
    """Return Gaussian similarities on the exact native four-wire angle differences."""
    difference = angle_differences(bin_rows, pairs)
    return torch.exp(-GAMMA*torch.sum(difference.square(), dim=-1))


def relation_term(student_bins, teacher_bins, student_pairs, teacher_pairs):
    """Build a live student loss against detached, correspondingly ordered teacher targets."""
    if student_bins.shape[0] != teacher_bins.shape[0]:
        raise ValueError("Expected the same number of aligned teacher/student semantic token rows")
    actual = pair_values(student_bins, student_pairs)
    fixed = pair_values(teacher_bins.detach(), teacher_pairs)
    return baselines.relation_loss(actual, fixed, delta=1.0)
