"""Pinned train-only vision data and portable training checkpoint operations."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import os

import torch
from torchvision.datasets import CIFAR10
from torchvision.datasets.mnist import read_image_file, read_label_file

from .cli import read_json, sha256

ROOT = Path(__file__).resolve().parents[2]


class _TrainOnlyCIFAR10(CIFAR10):
    # The upstream integrity check otherwise reads held-out test-batch bytes.
    test_list = []


@dataclass(frozen=True)
class VisionData:
    images: torch.Tensor
    labels: torch.Tensor
    provenance: dict

    def batch(self, ids, device, dtype):
        index = torch.tensor(ids, dtype=torch.long)
        return (self.images.index_select(0, index).to(device=device, dtype=dtype) / 255,
                self.labels.index_select(0, index).to(device=device))


def load_vision(dataset, directory):
    if dataset == "mnist":
        reference = "research/evidence/vision-verified/MNIST.json"
        names = ("MNIST/raw/train-images-idx3-ubyte", "MNIST/raw/train-labels-idx1-ubyte")
    elif dataset == "cifar10":
        reference = "research/evidence/vision-verified/CIFAR10.json"
        folder = CIFAR10.base_folder
        names = tuple(f"{folder}/{name}" for name, _ in CIFAR10.train_list)
    else:
        raise ValueError("Dataset must be mnist or cifar10.")
    known = read_json(ROOT / reference)
    files = {}
    for name in names:
        candidate = directory / name
        expected = known["files"][name]
        files[name] = {"bytes": candidate.stat().st_size, "sha256": sha256(candidate)}
        if any(files[name][key] != expected[key] for key in files[name]):
            raise ValueError(f"Pinned training bytes mismatch: {name}")
    if dataset == "mnist":
        images = read_image_file(str(directory / names[0])).unsqueeze(1)
        labels = read_label_file(str(directory / names[1]))
    else:
        data = _TrainOnlyCIFAR10(directory, train=True, download=False)
        images = torch.from_numpy(data.data).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(data.targets, dtype=torch.long)
        meta_name = f"{folder}/{CIFAR10.meta['filename']}"
        meta_path = directory / meta_name
        files[meta_name] = {"bytes": meta_path.stat().st_size, "sha256": sha256(meta_path),
                            "torchvision_reference_md5": CIFAR10.meta["md5"]}
    if len(images) != known["train_length"] or len(labels) != len(images):
        raise ValueError("Official train counts differ from the pinned input.")
    return VisionData(images, labels, {
        "dataset": dataset, "source_partition": "official train",
        "input_transform": "fixed-unit-scale-v1: raw uint8 divided by 255, no augmentation",
        "count": len(labels), "files": files, "source_reference": reference,
    })


def split_ids(size, training_count, development_count, seed):
    if min(training_count, development_count) < 1 or training_count + development_count > size:
        raise ValueError("Split sizes exceed the official training partition.")
    perm = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return {"dev": perm[:development_count], "train": perm[development_count:development_count+training_count]}


def json_hash(content):
    payload = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_save(path, payload):
    buffer = path.with_suffix(path.suffix + ".tmp")
    with buffer.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    buffer.replace(path)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assert_state_equal(actual, expected, path="state"):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype or not torch.equal(actual, expected):
            raise ValueError(f"Checkpoint tensor mismatch: {path}")
    elif isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f"Checkpoint mapping mismatch: {path}")
        for key in expected:
            assert_state_equal(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise ValueError(f"Checkpoint sequence mismatch: {path}")
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_state_equal(a, e, f"{path}/{index}")
    elif actual != expected:
        raise ValueError(f"Checkpoint value mismatch: {path}")
