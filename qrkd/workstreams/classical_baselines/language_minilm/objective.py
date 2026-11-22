"""Prospectively fixed MiniLMv2-style causal QQ/KK/VV objective for W2-MINILM1."""
from contextlib import contextmanager
import math
import struct

import torch
from torch.nn import functional as F

HEADS = 12
STUDENT_WIDTH = 384
TEACHER_WIDTH = 768
NATIVE_EDGES = ((0,1),(1,2),(0,1),(2,3))


def window_anchors_and_pairs(window):
    from qrkd.language_training import _eligible_positions

    anchors = tuple(_eligible_positions(window))
    pairs = tuple((i,j) for i,j in NATIVE_EDGES if j < len(anchors))
    return anchors,pairs


def _query_plan(anchors, pairs, length, device):
    anchors = tuple(anchors)
    if (not anchors or any(type(x) is not int or not 0 <= x < length for x in anchors)
            or any(i >= j for i,j in zip(anchors,anchors[1:]))):
        raise ValueError("Expected unique, chronological, physical predictor positions")
    occurrences = []
    for pair in pairs:
        if len(pair) != 2 or any(type(x) is not int or not 0 <= x < len(anchors) for x in pair):
            raise ValueError("Pair key is outside the semantic predictor anchors")
        i,j = pair
        if i == j:
            raise ValueError("Native query occurrences require distinct pair endpoints")
        occurrences.append(max(i,j))
    if not occurrences:
        raise ValueError("No structurally nondegenerate relation queries")
    positions = torch.tensor(anchors,dtype=torch.long,device=device)
    queries = torch.tensor(occurrences,dtype=torch.long,device=device)
    return positions,queries,positions[None,:] <= positions[queries,None]


def _role_log_rows(qkv, anchors, query_indices, mask, width, dtype):
    channels = width//HEADS
    bank = qkv[0].index_select(0,anchors).to(dtype).reshape(-1,3,HEADS,channels).permute(1,2,0,3)
    query = bank.index_select(2,query_indices)
    logits = (query @ bank.transpose(-1,-2)) / math.sqrt(channels)
    return F.log_softmax(logits.masked_fill(~mask, -torch.inf),dim=-1)


def causal_qkv_relation(student_qkv, teacher_qkv, anchor_indices, pairs):
    """Raw scalar KL. Both role captures come from the same native first physical row."""
    for raw,width in ((student_qkv, STUDENT_WIDTH),(teacher_qkv,TEACHER_WIDTH)):
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[-1] != 3*width or not raw.is_floating_point():
            raise ValueError(f"Expected one fused Q/K/V capture of width {3*width}")
    if student_qkv.shape[1] != teacher_qkv.shape[1] or student_qkv.device != teacher_qkv.device:
        raise ValueError("Teacher/student sequence or device mismatch")
    anchors,queries,allowed = _query_plan(anchor_indices,pairs,student_qkv.shape[1],student_qkv.device)
    dtype = torch.float64 if student_qkv.dtype == teacher_qkv.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=student_qkv.device.type,enabled=False):
        student = _role_log_rows(student_qkv,anchors,queries,allowed,STUDENT_WIDTH,dtype)
        teacher = _role_log_rows(teacher_qkv.detach(),anchors,queries,allowed,TEACHER_WIDTH,dtype)
        # Avoid a product between zero support and the indeterminate (-inf)-(-inf).
        safe_difference = teacher.masked_fill(~allowed,0) - student.masked_fill(~allowed,0)
        return (teacher.exp()*safe_difference).sum(dim=-1).mean()


@contextmanager
def capture_final_qkv(model):
    """Record the final GPT-2 fused projection from a caller's native forward."""
    captured = []
    layer = model.transformer.h[-1].attn.c_attn
    handle = layer.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    try:
        yield captured
    finally:
        handle.remove()


def joint_gradient_calibration(norm_rows):
    rows = tuple(norm_rows)
    if len(rows) != 4:
        raise ValueError("Calibration requires exactly four structurally valid fit anchors")
    numbers = tuple(row["batch_one_based"] for row in rows)
    if any(type(x) is not int or x < 1 for x in numbers) or any(i >= j for i,j in zip(numbers,numbers[1:])):
        raise ValueError("Calibration anchors must be strictly ordered native batch indices")
    reference = tuple(float(row["weighted_r1_grad_l2"]) for row in rows)
    raw = tuple(float(row["raw_minilm_grad_l2"]) for row in rows)
    if any(not math.isfinite(x) or x <= 0 for x in (*reference,*raw)):
        raise ValueError("Calibration gradients must have positive, finite full-parameter norms")
    coefficient = math.hypot(*reference) / math.hypot(*raw)
    try:
        stored = struct.unpack("f",struct.pack("f",coefficient))[0]
    except OverflowError as error:
        raise ValueError("Calibration coefficient is not representable in FP32") from error
    if not (math.isfinite(stored) and stored > 0):
        raise ValueError("Calibration coefficient is not representable as a positive finite FP32 value")
    return coefficient
