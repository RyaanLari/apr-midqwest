"""Offline target-pair caches and live classical RBF relation loss (EXT-005)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import re
from types import MappingProxyType

import torch
from torch.nn import functional as F

from . import dense


QUANTUM_TARGET = "S02_dense_fidelity_4w_r2"
CLASSICAL_TARGET = "rbf_mean_squared_difference_v1"
METHOD = "EXT005-offline-S02R2-to-RBF-v1"


@dataclass(frozen=True)
class TargetContext:
    bank_sha256: str
    teacher_sha256: str
    cohort: str
    view: str
    layer: str
    preprocessing: str
    kernel: str

    def __post_init__(self):
        for digest in (self.bank_sha256, self.teacher_sha256):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("Expected a lowercase SHA-256 identity")
        if any(not isinstance(x,str) or not x.strip() for x in
               (self.cohort,self.view,self.layer,self.preprocessing)):
            raise ValueError("Empty target context field")
        if self.kernel not in (QUANTUM_TARGET, CLASSICAL_TARGET):
            raise ValueError("Unsupported cached target kernel")


def _pair(a, b):
    if not isinstance(a,str) or not isinstance(b,str) or not a or not b:
        raise ValueError("Expected two nonempty semantic endpoint IDs")
    return (a,b) if a<=b else (b,a)


def rbf_pairs(features, indices):
    """Gaussian kernel with exponent minus the mean squared coordinate difference."""
    if features.ndim != 2 or not features.is_floating_point() or features.shape[1] < 1:
        raise ValueError("Expected floating rows of positive feature width")
    if indices.ndim != 2 or indices.shape[1] != 2 or indices.dtype != torch.long or indices.device != features.device:
        raise ValueError("Expected device-aligned int64 pair indices of shape [P,2]")
    if indices.numel() and (indices.min()<0 or indices.max()>=len(features)):
        raise IndexError("Pair index out of bounds")
    delta = features.index_select(0, indices[:,0])-features.index_select(0, indices[:,1])
    return torch.exp(-delta.square().mean(dim=1))


@dataclass(frozen=True, init=False)
class TargetCache:
    """Read-only semantic pair table bound to its producing teacher and feature provenance."""

    context: TargetContext
    entries: MappingProxyType

    def __init__(self, context, entries):
        if not isinstance(context, TargetContext):
            raise TypeError("Expected a TargetContext")
        table = {}
        for a,b,value in entries:
            pair = _pair(a,b)
            if pair in table or not math.isfinite(value) or not -1e-10 <= value <= 1+1e-10:
                raise ValueError("Invalid or duplicate symmetric target pair")
            table[pair] = float(value)
        if not table:
            raise ValueError("An empty target cache cannot supervise a student")
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "entries", MappingProxyType(table))

    def lookup(self, semantic_pairs, *, context, like):
        if context != self.context:
            raise ValueError("Requested context differs from the frozen target cache")
        values = [self.entries[_pair(a,b)] for a,b in semantic_pairs]
        return like.new_tensor(values, requires_grad=False)

    def save(self, path):
        # Canonical ordering makes the byte identity independent of dictionary insertion order.
        record = {"schema":"qrkd-pair-targets-v1", "context":asdict(self.context),
                  "targets":[[a,b,self.entries[(a,b)]] for a,b in sorted(self.entries)]}
        payload = (json.dumps(record,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n").encode()
        destination = Path(path)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            temporary.write_bytes(payload)
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def load(cls, path, *, sha256, context):
        payload = Path(path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError("Target cache bytes do not match registered SHA-256")
        record = json.loads(payload)
        if record["schema"] != "qrkd-pair-targets-v1" or TargetContext(**record["context"]) != context:
            raise ValueError("Incompatible serialized target cache")
        return cls(context, record["targets"])


@torch.no_grad()
def generate_targets(teacher_features, endpoint_ids, semantic_pairs, *, context):
    """Compute each requested unordered pair once on verified, already preprocessed teacher rows."""
    if teacher_features.ndim != 2 or teacher_features.dtype!=torch.float64 or teacher_features.device.type!="cpu":
        raise ValueError("Target generation requires CPU float64 feature rows")
    if teacher_features.shape[1]<1 or not torch.isfinite(teacher_features).all():
        raise ValueError("Teacher features must be finite with positive width")
    endpoints = tuple(endpoint_ids)
    if len(endpoints)!=len(teacher_features) or len(set(endpoints))!=len(endpoints):
        raise ValueError("One unique semantic ID is required per teacher row")
    index = {key:i for i,key in enumerate(endpoints)}
    unique = sorted({_pair(a,b) for a,b in semantic_pairs})
    if not unique:
        raise ValueError("At least one semantic pair is required")
    pairs = torch.tensor([[index[a],index[b]] for a,b in unique],dtype=torch.long)
    if context.kernel == QUANTUM_TARGET:
        values = dense.pair_values(teacher_features,pairs,dense.KernelSpec(4,2,"fidelity")).values
    elif context.kernel == CLASSICAL_TARGET:
        values = rbf_pairs(teacher_features,pairs)
    else:
        raise ValueError("Unsupported teacher relation")
    return TargetCache(context, ((a,b,v) for (a,b),v in zip(unique,values.tolist())))


def cached_rbf_loss(student_features, endpoint_ids, semantic_pairs, cache, *, context):
    """Resolve semantic pair occurrences against a live student and fixed offline teacher targets."""
    endpoints = tuple(endpoint_ids)
    if len(endpoints)!=len(student_features) or len(set(endpoints))!=len(endpoints):
        raise ValueError("One unique semantic ID is required per live student row")
    occurrences = tuple(semantic_pairs)
    if not occurrences:
        raise ValueError("Cannot average zero relation occurrences")
    index = {key:i for i,key in enumerate(endpoints)}
    pairs = torch.tensor([[index[a],index[b]] for a,b in occurrences],dtype=torch.long,device=student_features.device)
    student = rbf_pairs(student_features,pairs)
    target = cache.lookup(occurrences,context=context,like=student)
    return F.huber_loss(student,target,reduction="mean",delta=1.0)
