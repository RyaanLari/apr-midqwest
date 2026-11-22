"""Freeze train/dev membership, class counts and published table values; never loads official test."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import struct

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def labels_for(dataset, root):
    source = ROOT / "research/evidence/vision-verified" / ("MNIST.json" if dataset == "mnist" else "CIFAR10.json")
    files = json.loads(source.read_bytes())["files"]
    names = (["MNIST/raw/train-images-idx3-ubyte", "MNIST/raw/train-labels-idx1-ubyte"]
             if dataset == "mnist" else [f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)])
    hashes, label_arrays = {}, []
    for name in names:
        data = (root / name).read_bytes()
        hashes[name] = sha(data)
        if hashes[name] != files[name]["sha256"]:
            raise ValueError(f"Unexpected input SHA-256 for {name}")
        if dataset == "cifar10":
            values = pickle.loads(data, encoding="bytes")
            label_arrays.append(np.array(values[b"labels"], dtype=np.uint8))
        elif "labels" in name:
            assert struct.unpack(">II", data[:8]) == (2049, 60000)
            label_arrays.append(np.frombuffer(data, dtype=np.uint8, offset=8))
    return np.concatenate(label_arrays), hashes


def split_summary(labels, ids):
    ordered = np.asarray(ids, dtype="<i8")
    return {"rows": len(ids), "sorted_id_int64le_sha256": sha(ordered.tobytes()),
            "sorted_ids_compact_json_sha256": sha(json.dumps(ids, separators=(",", ":")).encode()),
            "first_12_sorted_ids": ids[:12], "last_12_sorted_ids": ids[-12:],
            "counts_by_numeric_class": np.bincount(labels[ordered], minlength=10).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="frozen SRC-001 comparison.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = json.loads((ROOT / "configs/experiments/rep_vision_queue_v1.json").read_bytes())
    provenance = {"registration": "37bc1d2046666372964db1931c0e6165dd8b165b", "datasets": {},
                  "split_seed": data["split_seed"], "torch": str(torch.__version__), "numpy": np.__version__}
    for name, conf in data["datasets"].items():
        labels, hashes = labels_for(name, args.data)
        permutation = torch.randperm(len(labels), generator=torch.Generator().manual_seed(data["split_seed"])).tolist()
        dev, train = sorted(permutation[:conf["dev_count"]]), sorted(permutation[conf["dev_count"]:])
        assert not set(dev).intersection(train)
        assert len(set(dev)) == conf["dev_count"] and len(set(train)) == conf["train_count"]
        assert len(dev) + len(train) == len(labels) and len(train) % data["batch_size"] == 0
        provenance["datasets"][name] = {"inputs": hashes, "train": split_summary(labels, train),
                                        "development": split_summary(labels, dev)}
    public_bytes = args.source.read_bytes()
    versions = json.loads(public_bytes)["versions"]
    provenance["published_source_sha256"] = sha(public_bytes)
    provenance["publication_comparators"] = {
        version: {name: values[table] for name, table in (("mnist","T1"),("cifar10","T2"))}
        for version, values in versions.items()
    }
    with args.output.open("x", newline="\n", encoding="utf-8") as handle:
        json.dump(provenance, handle, sort_keys=True, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
