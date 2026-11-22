"""Read registered BANK-001 paired raw features and predeclared sampler outputs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np


SCHEMA = "qrkd-feature-bank-v1"
PERMISSIONS = {"fit": "fit", "validation": "validate", "late": "late_score"}


def sha256(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256") if hasattr(hashlib, "file_digest") else None
        if digest is None:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def ids_digest(ids):
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def draw_pairs(size, count, seed):
    """Sample exact pair ranks without materializing the square of the cohort."""
    pairs = []
    for rank in random.Random(seed).sample(range(size * (size - 1) // 2), count):
        i, width = 0, size - 1
        while rank >= width:
            rank -= width
            width -= 1
            i += 1
        pairs.append((i, i + 1 + rank))
    return np.asarray(pairs, dtype=np.int64)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_capture(path, values, keys):
    values = np.asarray(values)
    if values.dtype != np.float32 or not np.isfinite(values).all() or len(values) != len(keys):
        raise ValueError("Expected finite, unscaled, float32 features for each endpoint")
    np.savez_compressed(path, values=values, keys=np.array(keys), valid=np.ones(len(keys), dtype=np.bool_))


@dataclass(frozen=True)
class Cell:
    rows: tuple
    student: np.ndarray
    teacher: np.ndarray
    pairs: np.ndarray
    valid: np.ndarray
    purpose: str
    step: int

    @property
    def keys(self):
        return tuple(row["key"] for row in self.rows)

    def pair_indices(self, endpoints):
        positions = {key: i for i, key in enumerate(self.keys)}
        try:
            result = [(positions[a], positions[b]) for a, b in endpoints]
        except KeyError as exc:
            raise ValueError("Endpoint does not belong to this cell") from exc
        return np.array(result, dtype=np.int64).reshape(-1, 2)

    def endpoint_pairs(self):
        keys = self.keys
        return tuple((keys[i], keys[j]) for i, j in self.pairs)

    def vectors(self, adapter):
        if adapter == "flatten_chw_C" and self.student.ndim == self.teacher.ndim == 4:
            return self.student.reshape(len(self.rows), -1), self.teacher.reshape(len(self.rows), -1)
        if adapter == "token_binmean32_v1" and self.student.ndim == self.teacher.ndim == 2:
            def reduce(x):
                if x.shape[1] % 32:
                    raise ValueError("Hidden width must be divisible by 32")
                return x.reshape(len(self.rows), 32, -1).mean(axis=-1)
            return reduce(self.student), reduce(self.teacher)
        raise ValueError("Adapter incompatible with captured feature axes")


class TrajectoryBank:
    """Open one modality's manifest. load() checks cohort and chronology before opening activations."""
    def __init__(self, root, *, expected_manifest_sha256=None):
        self.root = Path(root)
        manifest = self.root / "manifest.json"
        if expected_manifest_sha256 and sha256(manifest) != expected_manifest_sha256:
            raise ValueError("Bank manifest digest mismatch")
        self.manifest = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if self.manifest["schema"] != SCHEMA or set(self.manifest["cohorts"]) != set(PERMISSIONS):
            raise ValueError("Unsupported bank format or cohort declarations")
        self.steps = self.manifest["steps"]
        if len(self.steps) != 3 or self.steps[0] != 0 or self.steps != sorted(set(self.steps)):
            raise ValueError("Expected three chronological checkpoints beginning at zero")
        # Group hashes disclose membership integrity without opening future labels or features.
        groups = [set(self.manifest["cohorts"][name]["group_hashes"]) for name in PERMISSIONS]
        if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Source groups overlap across approximation partitions")

    def _file(self, name):
        if Path(name).name != name or name not in self.manifest["files"]:
            raise ValueError("Unregistered bank file")
        path = self.root / name
        meta = self.manifest["files"][name]
        if path.stat().st_size != meta["bytes"] or sha256(path) != meta["sha256"]:
            raise ValueError(f"Bank file integrity check failed for {name}")
        return path

    def load(self, cohort, step, *, purpose):
        if cohort not in PERMISSIONS or purpose != PERMISSIONS[cohort]:
            raise ValueError("Access purpose inconsistent with the registered cohort")
        limit = {"fit": 1, "validation": 2, "late": 3}[cohort]
        if type(step) is not int or step not in self.steps[:limit]:
            raise ValueError("Checkpoint unavailable for this cohort and purpose")
        record = self.manifest["cohorts"][cohort]
        rows = tuple(json.loads(self._file(record["rows"]).read_text(encoding="utf-8-sig")))
        keys = tuple(r["key"] for r in rows)
        groups = {hashlib.sha256(r["group_id"].encode()).hexdigest() for r in rows}
        if groups != set(record["group_hashes"]) or len(set(keys)) != len(keys) or ids_digest(keys) != record["ordered_key_sha256"]:
            raise ValueError("Endpoint identity or source-group mismatch")
        arrays = []
        for role, name in (("student", record["students"][str(step)]), ("teacher", record["teacher"])):
            with np.load(self._file(name), allow_pickle=False) as source:
                x, captured, valid = source["values"], tuple(source["keys"].tolist()), source["valid"]
            shape = (len(keys), *self.manifest["feature_shapes"][role])
            if captured != keys or x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"{role} shape, feature or semantic row mismatch")
            if valid.dtype != np.bool_ or valid.shape != (len(keys),) or not valid.all() or not all(r["valid"] for r in rows):
                raise ValueError("Masked or misaligned feature rows")
            x.setflags(write=False)
            arrays.append(x)
        pairs = np.load(self._file(record["pairs"]), allow_pickle=False)
        if pairs.dtype != np.int64 or not np.array_equal(pairs, draw_pairs(len(keys), record["pair_count"], record["pair_seed"])):
            raise ValueError("Registered pair occurrence/order mismatch")
        pairs.setflags(write=False)
        valid.setflags(write=False)
        return Cell(rows, arrays[0], arrays[1], pairs, valid, purpose, step)
