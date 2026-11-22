"""Retain raw run bytes from a registered role in the integration checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path


def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def check_directory(folder: Path) -> None:
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or folder.is_symlink() or getattr(info, "st_file_attributes", 0) & 1024:
        raise ValueError(f"Expected a regular artifact directory: {folder}")


def inventory(folder: Path) -> dict[str, dict]:
    check_directory(folder)
    files = {}
    for path in sorted(folder.rglob("*")):
        metadata = path.lstat()
        if path.is_symlink() or getattr(metadata, "st_file_attributes", 0) & 1024:
            raise ValueError(f"Unexpected link or reparse point: {path}")
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"Unexpected nonregular artifact: {path}")
        files[path.relative_to(folder).as_posix()] = fingerprint(path)
    if not files:
        raise ValueError(f"No files in {folder}")
    return files


def retain(root: Path, role: str, run_id: str, *, append_only: bool = False,
           collection: str | None = None) -> dict:
    names = (run_id,) if collection is None else (collection, run_id)
    if any(not name or name in {".", ".."} or Path(name).name != name or ":" in name for name in names):
        raise ValueError("Use individual directory names without a path or drive.")
    registry = json.loads((root / "state/agents.json").read_text(encoding="utf-8"))
    producer = Path(registry["roles"][role]["worktree"])
    source_store = producer / "artifacts"
    store = root / "artifacts"
    store.mkdir(exist_ok=True)
    check_directory(store)
    check_directory(source_store)
    relative_dir = Path("artifacts", *names).as_posix()
    index = root / "research/evidence/retained" / (run_id + ".json")
    if index.is_file():
        registered = json.loads(index.read_text(encoding="utf-8"))
        if (registered["canonical_directory"], registered["role"]) != (relative_dir, role):
            raise ValueError(f"Run identity already registered elsewhere: {run_id}")
    if collection is not None:
        source_store = source_store / collection
        check_directory(source_store)
        store = store / collection
        store.mkdir(exist_ok=True)
        check_directory(store)
    source = source_store / run_id
    dest = store / run_id
    expected = inventory(source)
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix=".retain-", dir=store) as temporary:
            staged = Path(temporary) / run_id
            shutil.copytree(source, staged, symlinks=True)
            if inventory(staged) != expected:
                raise ValueError(f"Copy no longer matches the source snapshot: {run_id}")
            staged.rename(dest)
    present = inventory(dest)
    if append_only and present.items() <= expected.items():
        for relative in expected.keys() - present.keys():
            path = dest / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stage:
                temporary = Path(stage.name)
                try:
                    with (source / relative).open("rb") as handle:
                        shutil.copyfileobj(handle, stage)
                    stage.close()
                    if fingerprint(temporary) != expected[relative]:
                        raise ValueError(f"Source changed: {relative}")
                    os.link(temporary, path)
                finally:
                    stage.close()
                    temporary.unlink(missing_ok=True)
    if inventory(dest) != expected:
        raise ValueError(f"Existing canonical files differ from the source: {run_id}")
    record = {"run_id": run_id, "role": role, "canonical_directory": relative_dir,
              "files": expected}
    index.parent.mkdir(parents=True, exist_ok=True)
    if index.exists():
        previous = json.loads(index.read_text(encoding="utf-8"))
        if previous == record:
            return {"run_id": run_id, "files_verified": len(expected), "record": str(index)}
        if not (append_only and previous["role"] == role and previous["run_id"] == run_id
                and previous["canonical_directory"] == record["canonical_directory"]
                and previous["files"].items() <= expected.items()):
            raise ValueError(f"Existing retention record differs: {index}")
        # The coordinator's prior Git checkpoint preserves the earlier receipt.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=index.parent, delete=False) as handle:
            handle.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            temporary = Path(handle.name)
        temporary.replace(index)
    else:
        with index.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return {"run_id": run_id, "files_verified": len(expected), "record": str(index)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--append-only", action="store_true",
                        help="Allow late files only if all previously retained bytes match.")
    parser.add_argument("--collection", help="Retain a completed trial within a named experiment queue.")
    args = parser.parse_args()
    for run in args.runs:
        print(json.dumps(retain(args.root.resolve(), args.role, run, append_only=args.append_only,
                                collection=args.collection)))
