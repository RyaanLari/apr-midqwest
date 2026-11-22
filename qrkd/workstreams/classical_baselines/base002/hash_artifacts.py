"""Fingerprint finished BASE-002 raw outputs for custody transfer."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("artifact_root", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.artifact_root.resolve(strict=True)
    out = args.output.resolve()
    files = {}
    for source in sorted(root.rglob("*")):
        if not source.is_file() or source == out or source.name == ".segment.lock" or source.suffix == ".tmp":
            continue
        rel = source.relative_to(root).as_posix()
        length = source.stat().st_size
        value = sha(source)
        if length != source.stat().st_size:
            raise ValueError(f"Artifact changed while retaining it: {rel}")
        files[rel] = {"bytes": length, "sha256": value}
    payload = {"root": str(root), "files_retained": len(files),
               "total_bytes": sum(row["bytes"] for row in files.values()), "files": files}
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(files), "bytes": payload["total_bytes"], "manifest_sha256": sha(out)}))


if __name__ == "__main__":
    main()
