"""Device-resident train-only image batches and matched frozen-teacher objectives."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import baselines, dense, features
from .training import grouped_image_bank
from .training_io import json_hash, load_vision


@dataclass(frozen=True)
class ResidentVision:
    images: torch.Tensor
    labels: torch.Tensor
    provenance: dict

    @classmethod
    def load(cls, dataset: str, directory: Path, device: torch.device):
        data = load_vision(dataset, directory)
        return cls(data.images.to(device), data.labels.to(device), data.provenance)

    def batch(self, ids):
        index = torch.tensor(ids, dtype=torch.long, device=self.images.device)
        return self.images.index_select(0, index).float().div_(255), self.labels.index_select(0, index)


def frozen_split(data, development_count: int, split_seed: int, batch_size: int) -> dict:
    if not 0 < development_count < len(data.labels):
        raise ValueError("Development size must leave official train examples.")
    permutation = torch.randperm(len(data.labels), generator=torch.Generator().manual_seed(split_seed)).tolist()
    split = {"train": sorted(permutation[development_count:]), "dev": sorted(permutation[:development_count])}
    if len(split["train"]) % batch_size:
        raise ValueError("Freeze a split whose training side divides into complete batches.")
    return split


def vision_identity(data, split, model_source_hash):
    return json_hash({"data": data.provenance, "split": split, "model_source": model_source_hash})


def objective(model, images, labels, example_ids, *, archive, weights, options, draw, dataset):
    """Live student terms with fixed cached logits/taps under the same input view."""
    logits, spatial = model.forward_features(images)
    terms, meta = {}, {}
    if weights.get("task", 0):
        terms["task"] = baselines.task_cross_entropy(logits, labels)
    if archive is not None:
        logits_t, spatial_t = archive.get(example_ids)
    if weights.get("output_kd", 0):
        terms["output_kd"] = baselines.output_kd(logits, logits_t, temperature=options.temperature)
    for name, rows, function in (("rkd_distance", draw.distance, baselines.rkd_distance),
                                 ("rkd_angle", draw.angle, baselines.rkd_angle)):
        if weights.get(name, 0):
            # Both sides read the exact ordered, shared IDs, with a size-one image group.
            indices = torch.tensor(rows, dtype=torch.long, device=images.device)
            terms[name] = function(spatial.flatten(1), spatial_t.flatten(1), indices, delta=options.huber_delta)
    if weights.get("relation", 0):
        s = grouped_image_bank(spatial, example_ids, dataset=dataset, layer=model.feature_layer,
                               grid_id=model.grid_id, group_size=options.group_size)
        t = grouped_image_bank(spatial_t, example_ids, dataset=dataset, layer=archive.feature_layer,
                               grid_id=archive.grid_id, group_size=options.group_size)
        pairs = features.indexed_pairs(s.keys, draw.quantum)
        matched = features.pair_features(t, s, pairs)
        ks = dense.pair_values(s.values, matched.student_indices, options.kernel)
        kt = dense.pair_values(t.values, matched.teacher_indices, options.kernel)
        if not ks.values.requires_grad or kt.values.requires_grad:
            raise RuntimeError("Expected a live student and fixed teacher relation.")
        terms["relation"] = baselines.relation_loss(ks.values, kt.values, delta=options.huber_delta)
        meta = {"student": ks.metadata, "teacher": kt.metadata}
    return logits, terms, meta


@torch.no_grad()
def evaluate(model, data, ids, batch_size):
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=data.images.device)
    correct = torch.zeros((), dtype=torch.long, device=data.images.device)
    for start in range(0, len(ids), batch_size):
        x, y = data.batch(ids[start:start + batch_size])
        logits = model(x)
        total += F.cross_entropy(logits, y, reduction="sum").double()
        correct += (logits.argmax(dim=1) == y).sum()
    nll, hits = float(total), int(correct)
    return {"examples": len(ids), "correct": hits, "accuracy": hits / len(ids),
            "total_nll": nll, "mean_nll": nll / len(ids)}


def optimize(model, optimizer, loss, *, strict_grad_check):
    if loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise ValueError("Expected finite scalar optimization objective.")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if strict_grad_check:
        checks = torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None])
        if not bool(checks.all()):
            raise ValueError("Nonfinite model gradient.")
    optimizer.step()
