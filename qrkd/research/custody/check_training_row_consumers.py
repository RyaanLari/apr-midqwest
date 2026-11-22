"""Trace training-row identity after the EXT-004 positional digest error."""

import gzip
import hashlib
import json
import subprocess
from pathlib import Path

from .build_vision import capture


def check_domain(root, name):
    physical, sources = capture(root / "data/vision", name, include_test=False)
    directory = root / "research/evidence/custody/v1/vision"
    with gzip.open(directory / f"{name}.rows.jsonl.gz", "rt", encoding="utf-8") as stream:
        ledger = {row["id"]: row for row in map(json.loads, stream) if row["split"] == "train"}
    if len(ledger) != len(physical):
        raise ValueError(f"Physical and recorded training rows have different counts for {name}")
    ordered = hashlib.sha256()
    for row in physical:
        expected = ledger[row["id"]]
        digest = row["content"]
        salt = json.dumps(["qrkd-PROTO001-v1-dev-groups", name, digest], separators=(",", ":")).encode()
        value = int.from_bytes(hashlib.sha256(salt).digest()[:4], "big")
        side = "dev" if 10000 * value // 2**32 >= 9000 else "train"
        if (expected["content"], expected["component"], expected["lane"]) != (digest, digest, side):
            raise ValueError(f"Wrong physical digest, group or bucket: {name}/{row['id']}")
        ordered.update(bytes.fromhex(digest))
    selected = json.loads((directory / f"{name}.selected.json").read_bytes())
    counts = {}
    for side in ("train", "dev"):
        ids = selected[side]
        if len(set(ids)) != len(ids) or any(ledger[f"train:{i:05d}"]["lane"] != side for i in ids):
            raise ValueError(f"Selected {name} {side} rows disagree with the training ledger")
        counts[side] = len(ids)
    return {"physical_training_rows_verified": len(physical), "selected_rows_verified": counts,
            "physical_order_digest_sha256": ordered.hexdigest(), "source_files_sha256": sources}


def audit(root):
    refs = subprocess.check_output(["git", "for-each-ref", "--format=%(refname:short)",
                                    "refs/heads/agents/*", "refs/heads/main"], cwd=root, text=True).splitlines()
    locations = {}
    for ref in refs:
        commit = subprocess.check_output(["git", "rev-parse", ref], cwd=root, text=True).strip()
        command = ["git", "grep", "-Il", "-e", "official-train-sha256.bin", "-e", "training-groups-20261122",
                   "-e", "official_train_groups", commit, "--", "*.py"]
        result = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE)
        if result.returncode not in (0, 1):
            raise RuntimeError(f"Git source trace failed for {ref}")
        locations[ref] = {"commit": commit, "literal_reference_files":
                          [line.partition(":")[2] for line in result.stdout.splitlines()]}
    return {"protocol": "PROTO-001-P1 physical-row audit after EXT-004 preparation correction",
            "scope": "Training-source physical row hashes, side allocation and archived P1 fit/dev examples. Source trace covers literal references to the sorted digest store in tracked Python files at the listed revisions.",
            "training_domains": {name: check_domain(root, name) for name in ("mnist", "cifar10")},
            "source_trace": locations, "official_test_source_files_read": 0, "model_calls": 0}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parents[2]), indent=2))
