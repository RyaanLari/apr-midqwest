"""Archive sealed BASE-002 development records and verify their local model bytes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

from retain_run import check_directory, fingerprint


def build_archive(trial: Path, source: Path) -> bytes:
    check_directory(trial)
    receipt = json.loads((trial / "receipt.json").read_bytes())
    if receipt["job_id"] != trial.name or receipt["status"] not in {"complete", "censored", "failed"}:
        raise ValueError(f"Unsealed or mismatched trial: {trial}")
    checkpoint = trial / "student.latest.pt"
    expected = receipt["checkpoint_sha256"]
    if receipt["status"] == "complete" and not expected:
        raise ValueError(f"Completed trial has no checkpoint digest: {trial}")
    if checkpoint.is_symlink():
        raise ValueError(f"Expected a regular local checkpoint: {checkpoint}")
    model = fingerprint(checkpoint) if checkpoint.is_file() else None
    if (model and model["sha256"]) != expected:
        raise ValueError(f"Checkpoint does not match the terminal receipt: {trial}")
    files = {}
    for path in sorted(trial.iterdir()):
        if path.name == checkpoint.name:
            continue
        if path.is_symlink() or not path.is_file() or path.suffix not in {".json", ".jsonl"}:
            raise ValueError(f"Unexpected trial payload: {path}")
        files[path.name] = path.read_bytes()
    index = {"schema_version": 1, "role": "experiments", "source_directory": trial.relative_to(source).as_posix(),
             "job_id": trial.name, "status": receipt["status"], "source_commit": receipt["runtime"]["source_commit"],
             "model": {"name": checkpoint.name, **model} if model else None,
             "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                       for name, data in files.items()}}
    files["archive-index.json"] = (json.dumps(index, indent=2) + "\n").encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            member = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            bundle.writestr(member, data)
    return buffer.getvalue()


def archive(root: Path, collection: str, study: str, phase: str, verify_existing: bool) -> int:
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in (collection, study)):
        raise ValueError("Choose single experiment directory names.")
    agents = json.loads((root / "state/agents.json").read_text(encoding="utf-8"))
    producer = Path(agents["roles"]["experiments"]["worktree"])
    source = producer / "artifacts" / collection / study / phase
    check_directory(source)
    destination = root / "research/evidence/base002-language-receipts" / collection / study / phase
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for receipt in sorted(source.glob("*/receipt.json")):
        target = destination / (receipt.parent.name + ".zip")
        if target.exists() and not verify_existing:
            with zipfile.ZipFile(target) as existing:
                if existing.read("receipt.json") != receipt.read_bytes():
                    raise ValueError(f"A previously sealed receipt changed: {target}")
            continue
        payload = build_archive(receipt.parent, producer)
        if target.exists():
            with zipfile.ZipFile(target) as saved, zipfile.ZipFile(io.BytesIO(payload)) as rebuilt:
                if saved.namelist() != rebuilt.namelist() or any(
                    saved.read(name) != rebuilt.read(name) for name in saved.namelist()
                ):
                    raise ValueError(f"A previously archived trial changed: {target}")
        else:
            with tempfile.NamedTemporaryFile(dir=destination, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            try:
                os.link(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection")
    parser.add_argument("study")
    parser.add_argument("phase", choices=("trial", "compute"))
    parser.add_argument("--verify-existing", action="store_true", help="Rehash all previously archived model files.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(f"Verified model and metadata for {archive(root, args.collection, args.study, args.phase, args.verify_existing)} trials.")
