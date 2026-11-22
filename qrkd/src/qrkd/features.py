"""Versioned adapters and semantic endpoint pairing for SPEC-001.

PyTorch is an optional dependency of the feature module. Building an adapter never
moves a hidden tensor off its device or breaks the student's autograd graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import Sequence

import torch


def _integer(value: int, label: str, lower: int = 0) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} requires an integer")
    value = index(value)
    if value < lower:
        raise ValueError(f"{label} must be at least {lower}")
    return value


def _label(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("An explicit nonempty identity or layer label is required")


@dataclass(frozen=True)
class TokenKey:
    sample_id: str
    document_id: str
    offset: int
    token_id: int

    def __post_init__(self):
        _label(self.sample_id)
        _label(self.document_id)
        _integer(self.offset, "document offset")
        _integer(self.token_id, "token ID")


@dataclass(frozen=True)
class ChunkKey:
    token: TokenKey
    band: int


@dataclass(frozen=True, order=True)
class ImageKey:
    sample_id: str
    view: str

    def __post_init__(self):
        _label(self.sample_id)
        _label(self.view)


@dataclass(frozen=True)
class GroupKey:
    members: tuple[ImageKey, ...]


@dataclass(frozen=True)
class SpatialKey:
    group: GroupKey
    y: int
    x: int


Key = TokenKey | ChunkKey | GroupKey | SpatialKey
Pair = tuple[Key, Key]


@dataclass(frozen=True)
class FeatureBank:
    values: torch.Tensor
    keys: tuple[Key, ...]
    method: str
    layer: str
    source_shape: tuple[int, ...]
    # The paired banks must use the same bands/grid; layers and native widths may differ.
    alignment: tuple

    def __post_init__(self):
        _label(self.layer)
        if self.values.ndim != 2 or self.values.shape[0] != len(self.keys):
            raise ValueError("Feature row count and semantic key count must agree")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("Duplicate semantic row identity")


def decode_flat32(row: int, batch: int, length: int, width: int) -> tuple[int, int, int]:
    """Decode a literal physical reshape(-1,32) index on one model."""
    row = _integer(row, "row")
    batch = _integer(batch, "batch", 1)
    length = _integer(length, "length", 1)
    width = _integer(width, "width", 1)
    if width % 32:
        raise ValueError("Hidden width must be divisible by 32")
    token, chunk = divmod(row, width // 32)
    b, t = divmod(token, length)
    if b >= batch:
        raise IndexError("Row beyond this model's feature table")
    return b, t, chunk


def token_features(hidden: torch.Tensor, metadata: Sequence[Sequence[TokenKey | None]],
                   *, layer: str, bands: int = 1) -> FeatureBank:
    """Encode valid token objects (or relative bands) by 32 ordered bin means."""
    if hidden.ndim != 3 or not hidden.is_floating_point():
        raise ValueError("Expected a floating [batch,time,width] hidden tensor")
    batch, length, width = hidden.shape
    bands = _integer(bands, "bands", 1)
    if width == 0 or width % (32 * bands):
        raise ValueError("Width must divide into the declared bands of 32 bins")
    if len(metadata) != batch or any(len(row) != length for row in metadata):
        raise ValueError("Metadata shape differs from [batch,time]")
    rows, tokens = [], []
    for b, sequence in enumerate(metadata):
        for t, key in enumerate(sequence):
            if key is None:
                continue
            if not isinstance(key, TokenKey):
                raise TypeError("Expected TokenKey or None at each physical position")
            rows.append(b * length + t)
            tokens.append(key)
    indices = torch.tensor(rows, device=hidden.device, dtype=torch.long)
    valid = hidden.reshape(batch * length, width).index_select(0, indices)
    values = valid.reshape(len(rows), bands, 32, width // (32 * bands)).mean(-1)
    if bands == 1:
        keys = tuple(tokens)
        method = "token_binmean32_v1"
    else:
        keys = tuple(ChunkKey(token, c) for token in tokens for c in range(bands))
        method = "relative_chunk_binmean32_v1"
    return FeatureBank(values.reshape(-1, 32), keys, method, layer, tuple(hidden.shape), (bands,))


def image_features(hidden: torch.Tensor, sample_keys: Sequence[ImageKey],
                   groups: Sequence[Sequence[ImageKey]], *, layer: str, grid_id: str,
                   spatial: bool = False) -> FeatureBank:
    """Mean-pool declared member sets; flatten CHW or return a vector per grid cell."""
    _label(grid_id)
    if hidden.ndim != 4 or not hidden.is_floating_point() or min(hidden.shape) < 1:
        raise ValueError("Expected a nonempty floating [batch,channels,height,width] activation")
    batch, channels, height, width = hidden.shape
    if len(sample_keys) != batch or not all(isinstance(k, ImageKey) for k in sample_keys):
        raise ValueError("Expected one ImageKey per image")
    positions = {key: b for b, key in enumerate(sample_keys)}
    members = [k for group in groups for k in group]
    if len(positions) != batch or len(members) != batch or set(members) != set(sample_keys):
        raise ValueError("Groups must partition the full set of unique input samples")
    keys, pooled = [], []
    for group in groups:
        if not group:
            raise ValueError("An image group must have members")
        key = GroupKey(tuple(sorted(group)))
        local = [positions[k] for k in key.members]
        pooled.append(hidden[local].mean(0))
        if spatial:
            keys.extend(SpatialKey(key, y, x) for y in range(height) for x in range(width))
        else:
            keys.append(key)
    values = torch.stack(pooled)
    if spatial:
        matrix = values.permute(0, 2, 3, 1).reshape(-1, channels)
        method = "image_group_spatial_v1"
    else:
        matrix = values.flatten(1)
        method = "image_group_chw_v1"
    return FeatureBank(matrix, tuple(keys), method, layer, tuple(hidden.shape), (grid_id, height, width))


def indexed_pairs(catalog: Sequence[Key], pairs: Sequence[tuple[int, int]]) -> tuple[Pair, ...]:
    """Turn an explicit ordered draw into reusable semantic endpoint pairs."""
    if len(set(catalog)) != len(catalog):
        raise ValueError("Canonical object catalog contains duplicate keys")
    return tuple((catalog[_integer(i, "pair index")], catalog[_integer(j, "pair index")])
                 for i, j in pairs)


@dataclass(frozen=True)
class PairedFeatures:
    pairs: tuple[Pair, ...]
    teacher_indices: torch.Tensor
    student_indices: torch.Tensor
    teacher: torch.Tensor
    student: torch.Tensor


def pair_features(teacher: FeatureBank, student: FeatureBank, pairs: Sequence[Pair]) -> PairedFeatures:
    """Resolve shared objects separately on each side. Output shape is [pairs,2,features]."""
    if (teacher.method, teacher.alignment) != (student.method, student.alignment):
        raise ValueError("Incompatible feature methods, relative bands or spatial grids")
    if set(teacher.keys) != set(student.keys):
        raise ValueError("Teacher/student valid semantic object sets differ")
    pairs = tuple(pairs)

    def indices(bank):
        positions = {k: i for i, k in enumerate(bank.keys)}
        rows = [(positions[a], positions[b]) for a, b in pairs]
        return torch.tensor(rows, device=bank.values.device, dtype=torch.long).reshape(-1, 2)

    ti, si = indices(teacher), indices(student)
    return PairedFeatures(pairs, ti, si, teacher.values.detach()[ti], student.values[si])
