"""Frozen vision teacher outputs keyed by exact native training IDs and view."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .cli import sha256
from .training import freeze_teacher, model_digest
from .training_io import atomic_save, read_checkpoint
from .training_vision import architecture
from .vision_models import build_vision_model


@dataclass(frozen=True)
class TeacherArchive:
    logits: torch.Tensor
    spatial: torch.Tensor
    index: torch.Tensor
    feature_layer: str
    grid_id: str

    def get(self, ids):
        selected = self.index[torch.as_tensor(ids, dtype=torch.long, device=self.index.device)]
        if torch.any(selected < 0):
            raise ValueError("Teacher cache does not cover these train identities.")
        return self.logits.index_select(0, selected), self.spatial.index_select(0, selected)


@torch.no_grad()
def load_teacher_cache(path, teacher_path, data, train_ids, contract, config, device):
    checkpoint = read_checkpoint(teacher_path)
    teacher = build_vision_model(config["dataset"], "teacher").to(device)
    if (checkpoint["role"], checkpoint["dataset_contract"], checkpoint["architecture"]) != (
        "teacher", contract, architecture(teacher)
    ):
        raise ValueError("Teacher checkpoint does not match the dataset, split and model.")
    if checkpoint["epochs"] != config["epochs"]:
        raise ValueError("Teacher checkpoint does not cover registered full epochs.")
    teacher.load_state_dict(checkpoint["state"])
    freeze_teacher(teacher)
    if model_digest(teacher) != checkpoint["fingerprint"]:
        raise ValueError("Frozen teacher does not match its checkpoint fingerprint.")
    identity = {"dataset_contract": contract, "teacher_sha256": sha256(teacher_path),
                "architecture": architecture(teacher), "dtype": "float32",
                "device": str(device), "batch_size": config["batch_size"]}
    generated = not path.is_file()
    if generated:
        logits = torch.empty((len(train_ids), 10), dtype=torch.float32)
        spatial = torch.empty((len(train_ids), *teacher.feature_shape), dtype=torch.float32)
        width = config["batch_size"]
        for start in range(0, len(train_ids), width):
            end = start + width
            images, _ = data.batch(train_ids[start:end])
            s, h = teacher.forward_features(images)
            logits[start:end] = s.cpu()
            spatial[start:end] = h.cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(path, {"identity": identity, "train_ids": torch.tensor(train_ids, dtype=torch.long),
                           "logits": logits, "spatial": spatial})
        payload = {"logits": logits, "spatial": spatial, "identity": identity,
                   "train_ids": torch.tensor(train_ids, dtype=torch.long)}
    else:
        payload = read_checkpoint(path)
    if payload["identity"] != identity or payload["train_ids"].tolist() != train_ids:
        raise ValueError("Teacher cache logit/feature identity diverges from the registered run.")
    index = torch.full((len(data.labels),), -1, dtype=torch.long, device=device)
    index[torch.as_tensor(train_ids, dtype=torch.long, device=device)] = torch.arange(len(train_ids), device=device)
    archive = TeacherArchive(payload["logits"].to(device), payload["spatial"].to(device),
                             index, teacher.feature_layer, teacher.grid_id)
    probe = list(reversed(train_ids[:config["batch_size"]]))
    images, _ = data.batch(probe)
    exact_logits, exact_spatial = teacher.forward_features(images)
    cached_logits, cached_spatial = archive.get(probe)
    torch.testing.assert_close(cached_logits, exact_logits, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(cached_spatial, exact_spatial, atol=3e-6, rtol=3e-6)
    return archive, teacher, {
        "path": str(path), "file_sha256": sha256(path), "generated_in_process": generated,
        "teacher_path": str(teacher_path), "teacher_sha256": identity["teacher_sha256"],
        "teacher_fingerprint": checkpoint["fingerprint"], "dataset_contract": contract, "count": len(train_ids),
        "live_logits_max_error": float((cached_logits - exact_logits).abs().max()),
        "live_spatial_max_error": float((cached_spatial - exact_spatial).abs().max()),
    }
