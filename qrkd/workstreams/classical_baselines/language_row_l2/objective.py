"""Exact historical row-L2 R1 replacement on native token feature rows."""
from dataclasses import asdict

import torch
from torch.nn import functional as F

EPSILON = 1e-12
COEFFICIENT = .025
EDGES = ((0,1),(1,2),(0,1),(2,3))


def normalize_rows(bins):
    """GEOM-001-W2-V1's p=2 row normalization; ordinary mixed precision promotes to FP32."""
    if bins.ndim != 2 or bins.shape[-1] != 32 or not bins.is_floating_point():
        raise ValueError("Expected 32 actual contiguous pooled features per token")
    dtype=torch.float64 if bins.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=bins.device.type, enabled=False):
        return F.normalize(bins.to(dtype),p=2,dim=-1,eps=EPSILON)


def ordered_values(bins,pairs,baselines):
    """Keep the exact native trig kernel after replacing only its width normalization."""
    with torch.autocast(device_type=bins.device.type,enabled=False):
        normalized=normalize_rows(bins)
        return baselines.kernel_values(normalized,pairs,baselines.KernelSpec("trig_r1",n_qubits=4))


def relation_term(student_bins,teacher_bins,student_pairs,teacher_pairs,baselines):
    if student_bins.shape[0]!=teacher_bins.shape[0]:
        raise ValueError("Unmatched teacher/student row occurrence tables")
    with torch.autocast(device_type=student_bins.device.type,enabled=False):
        s=ordered_values(student_bins,student_pairs,baselines)
        t=ordered_values(teacher_bins.detach(),teacher_pairs,baselines)
        result=baselines.relation_loss(s,t,delta=1.)
    if torch.is_grad_enabled() and (not s.requires_grad or t.requires_grad):
        raise ValueError("Expected live student and detached teacher auxiliary term")
    return result


def semantic_terms(native,hs,ht,window):
    """First-window native semantic route, returning its raw Huber term and aligned keys."""
    sb,tb,key=native._banks(hs,ht,window)
    pairs=[(i,j) for i,j in EDGES if j<len(key)]
    triples=[(i,j,k) for i,j,k in ((0,1,2),(1,2,3)) if k<len(key)]
    plan={"keys":[asdict(k) for k in key],"pairs":pairs,"triples":triples}
    if not pairs:
        return {},plan
    aligned=native.features.pair_features(tb,sb,native.features.indexed_pairs(sb.keys,pairs))
    loss=relation_term(sb.values,tb.values,aligned.student_indices,aligned.teacher_indices,native.baselines)
    return {"relation":loss},plan
