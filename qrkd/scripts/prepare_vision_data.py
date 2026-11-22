"""Cache a standard vision dataset and record its identity before training."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torchvision
from torchvision.datasets import CIFAR10, MNIST


def digests(handle) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    for block in iter(lambda: handle.read(1048576), b""):
        sha.update(block)
        md5.update(block)
    return sha.hexdigest(), md5.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mnist", "cifar10"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve()
    start = datetime.now(timezone.utc).isoformat()
    if args.dataset == "mnist":
        training = MNIST(root, train=True, download=True)
        raw = Path(training.raw_folder)
        package_files = {raw / name: md5 for name, md5 in MNIST.resources}
        mirrors = list(MNIST.mirrors)
    else:
        training = CIFAR10(root, train=True, download=True)
        package_files = {root / CIFAR10.filename: CIFAR10.tgz_md5}
        raw = root / CIFAR10.base_folder
        package_files.update({raw / name: md5 for name, md5 in
                              [*CIFAR10.train_list, *CIFAR10.test_list]})
        mirrors = [CIFAR10.url]
    files = {}
    for path, reference_md5 in package_files.items():
        with path.open("rb") as handle:
            actual_sha, actual_md5 = digests(handle)
        if actual_md5 != reference_md5:
            raise ValueError(f"Dataset checksum differs from torchvision: {path.name}")
        files[path.relative_to(root).as_posix()] = {
            "bytes": path.stat().st_size, "sha256": actual_sha,
            "torchvision_reference_md5": reference_md5}
        if args.dataset == "mnist":
            extracted = path.with_suffix("")
            with gzip.open(path, "rb") as packed, extracted.open("rb") as unpacked:
                expected, _ = digests(packed)
                observed, _ = digests(unpacked)
            if observed != expected:
                raise ValueError(f"Extracted IDX file differs from archive: {extracted.name}")
            files[extracted.relative_to(root).as_posix()] = {
                "bytes": extracted.stat().st_size, "sha256": observed,
                "verified_against": path.relative_to(root).as_posix()}
    code = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                   cwd=Path(__file__).resolve().parents[1], text=True).strip()
    receipt = {"dataset": args.dataset, "data_root": str(root),
               "loader": type(training).__name__, "torchvision": torchvision.__version__,
               "loader_urls": mirrors, "train_length": len(training), "files": files,
               "train_array_shape": list(training.data.shape), "commit": code,
               "python": sys.version, "platform": platform.platform(), "pid": os.getpid(),
               "started_utc": start, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "Official distribution integrity checked by torchvision. Loaded train=True. Test members accompany the public archive. No model or scoring procedure was invoked."}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(f"{args.dataset} training examples {len(training)}, hashed files {len(files)}")


if __name__ == "__main__":
    main()
