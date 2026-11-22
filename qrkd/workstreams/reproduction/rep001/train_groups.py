"""Audit raw-CHW duplicate groups across REP's official-train partitions without accessing test bytes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import struct

import numpy as np
import torch

from .queue import CONFIG, ROOT


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected training file digest for {path}")
    return data


def rows(dataset, data_root):
    specs = "MNIST" if dataset == "mnist" else "CIFAR10"
    files = json.loads((ROOT / f"research/evidence/vision-verified/{specs}.json").read_bytes())["files"]
    if dataset == "mnist":
        images = "MNIST/raw/train-images-idx3-ubyte"
        labels = "MNIST/raw/train-labels-idx1-ubyte"
        image_bytes = verified(data_root/images, files[images]["sha256"])
        label_bytes = verified(data_root/labels, files[labels]["sha256"])
        assert struct.unpack(">4I", image_bytes[:16]) == (2051, 60000, 28, 28)
        assert struct.unpack(">2I", label_bytes[:8]) == (2049, 60000)
        yield from zip(np.frombuffer(image_bytes, dtype=np.uint8, offset=16).reshape(-1,784),
                       np.frombuffer(label_bytes, dtype=np.uint8, offset=8))
    else:
        for i in range(1, 6):
            name = f"cifar-10-batches-py/data_batch_{i}"
            batch = pickle.loads(verified(data_root/name, files[name]["sha256"]), encoding="bytes")
            assert batch[b"data"].dtype == np.uint8 and batch[b"data"].shape == (10000,3072)
            # CIFAR's official Python batches store planar R, then G, then B.
            yield from zip(batch[b"data"], batch[b"labels"])


def write_groups(path, groups):
    # 32-byte binary digests sorted lexicographically, no separators.
    payload = b"".join(sorted(groups))
    with path.open("xb") as handle:
        handle.write(payload)
    return {"filename": path.name, "rows": len(groups), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def audit(dataset, conf, split_seed, data_root, output):
    count = conf["train_count"]+conf["dev_count"]
    order = torch.randperm(count, generator=torch.Generator().manual_seed(split_seed))
    dev_ids = set(order[:conf["dev_count"]].tolist())
    counts = {"train": Counter(), "dev": Counter()}
    classes = defaultdict(set)
    for i, (image, label) in enumerate(rows(dataset, data_root)):
        group = hashlib.sha256(image.tobytes(order="C")).digest()
        partition = "dev" if i in dev_ids else "train"
        counts[partition][group] += 1
        classes[group].add(int(label))
    assert sum(counts["train"].values()) == conf["train_count"]
    assert sum(counts["dev"].values()) == conf["dev_count"]
    overlap = set(counts["train"]).intersection(counts["dev"])
    total = counts["train"] + counts["dev"]
    return {
        "official_train_groups": write_groups(output / f"{dataset}-official-train-sha256.bin", total),
        "rows_total": sum(total.values()), "nonunique_groups": sum(n>1 for n in total.values()),
        "rows_in_nonunique_groups": sum(n for n in total.values() if n>1),
        "groups_with_multiple_labels": sum(len(values)>1 for values in classes.values()),
        "train_group_count": len(counts["train"]), "dev_group_count": len(counts["dev"]),
        "cross_partition_groups": len(overlap),
        "training_rows_from_cross_partition_groups": sum(counts["train"][g] for g in overlap),
        "development_rows_from_cross_partition_groups": sum(counts["dev"][g] for g in overlap),
        "cross_partition_group_sha256": [g.hex() for g in sorted(overlap)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_bytes())
    args.output.mkdir()
    result = {name: audit(name, d, config["split_seed"], args.data, args.output)
              for name, d in config["datasets"].items()}
    with (args.output/"summary.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
