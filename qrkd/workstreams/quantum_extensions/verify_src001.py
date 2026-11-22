"""Validate SRC-001 snapshot bytes and reconcile published MerLin test accuracies."""
import argparse
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_bytes())


def check(root):
    frozen = read_json(Path(__file__).with_name("src001_sources.json"))
    for entry in frozen["sources"]:
        if "sha256" not in entry:
            if "error" not in entry or (root / entry["path"]).exists():
                raise ValueError(f"Invalid inaccessible-source record: {entry}")
            continue
        data = (root / entry["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"] or len(data) != entry["bytes"]:
            raise ValueError(f"Byte mismatch: {entry['path']}")
        if "git_blob_oid" in entry:
            obj = f"blob {len(data)}\0".encode("ascii") + data
            if hashlib.sha1(obj).hexdigest() != entry["git_blob_oid"]:
                raise ValueError(f"Git blob mismatch: {entry['path']}")

    rows = []
    for dataset in ("mnist", "cifar10"):
        stem = root / "merlin" / "results"
        history = read_json(stem / f"history_combined_{dataset}_10epochs.json")
        lines = (stem / f"report_{dataset}_10epochs.txt").read_text().splitlines()
        names = set()
        for line in lines[2:]:
            variant, train, test, *_ = [value.strip() for value in line.split("|")]
            key = "Scratch" if variant == "F. scratch" else variant
            if key in names:
                raise ValueError(f"Duplicate row: {dataset} {key}")
            names.add(key)
            for field, reported in (("train_acc", train), ("test_acc", test)):
                series = history[key][field]
                if len(series) != 10 or f"{series[-1]:.2f}" != reported:
                    raise ValueError(f"History mismatch: {dataset} {key} {field}")
            rows.append({"dataset": dataset, "variant": variant, "train_pct": train, "test_pct": test})
        if names != set(history):
            raise ValueError(f"Different reported variants for {dataset}")
    return {"verified_payloads": sum("sha256" in s for s in frozen["sources"]),
            "failed_retrievals": sum("sha256" not in s for s in frozen["sources"]),
            "verified_git_blobs": sum("git_blob_oid" in s for s in frozen["sources"]),
            "evidence": "upstream reported final epoch; static reconciliation", "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    print(json.dumps(check(parser.parse_args().artifact_dir), indent=2))
