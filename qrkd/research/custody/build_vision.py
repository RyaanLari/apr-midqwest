"""Create the P1 vision identity ledger directly from verified image bytes."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from .ledger import file_hash, write_json, write_namespace

ROOT = Path(__file__).resolve().parents[2]


def image_bytes(dataset, payload, n):
    if dataset == "mnist":
        if struct.unpack(">4I", payload[:16]) != (2051, n, 28, 28) or len(payload) != 16 + n * 784:
            raise ValueError("Unexpected MNIST IDX image dimensions")
        return memoryview(payload)[16:], 784
    # These exact, SHA-verified Python2 batches hold one contiguous uint8 CHW
    # tensor in a BINSTRING. Slice that tensor without unpickling label fields.
    byte_count = n * 3072
    marker = b"T" + struct.pack("<I", byte_count)
    pos = payload.find(marker)
    end = pos + len(marker) + byte_count
    if (pos < 3 or payload.count(marker) != 1 or payload[pos - 3:pos] != b"tb\x89"
            or payload[end:end + 2] != b"tb"):
        raise ValueError("Unrecognized pinned CIFAR image buffer")
    return memoryview(payload)[pos + len(marker):end], 3072


def capture(root, dataset, include_test):
    stem = "MNIST" if dataset == "mnist" else "CIFAR10"
    registry = ROOT / "research/evidence/vision-verified" / f"{stem}.json"
    files = json.loads(registry.read_bytes())["files"]
    if dataset == "mnist":
        sources = [("train", "MNIST/raw/train-images-idx3-ubyte", 60000)]
        testing = ("test", "MNIST/raw/t10k-images-idx3-ubyte", 10000)
    else:
        sources = [("train", f"cifar-10-batches-py/data_batch_{i}", 10000) for i in range(1, 6)]
        testing = ("test", "cifar-10-batches-py/test_batch", 10000)
    if include_test:
        sources.append(testing)
    counts = {"test": 0, "train": 0}
    inputs, digests = [], {}
    for split, relative, n in sources:
        payload = (root / relative).read_bytes()
        observed = hashlib.sha256(payload).hexdigest()
        if observed != files[relative]["sha256"]:
            raise ValueError(f"Source digest mismatch for {relative}")
        images, stride = image_bytes(dataset, payload, n)
        for i in range(n):
            key = hashlib.sha256(images[i * stride:(i + 1) * stride]).hexdigest()
            inputs.append({"id": f"{split}:{counts[split] + i:05d}", "split": split, "content": key})
        counts[split] += n
        digests[relative] = observed
    return inputs, digests


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-test-identities", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    started = datetime.now(timezone.utc).isoformat()
    namespaces = {}
    for name in ("mnist", "cifar10"):
        inputs, sources = capture(args.data_root, name, args.include_test_identities)
        namespaces[name] = write_namespace(args.output, name, inputs, sources, vision=True,
                                           include_test=args.include_test_identities)
    manifest = {
        "protocol": "PROTO-001-P1+A1", "operation": "identity-only vision group allocation",
        "code": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in
                          (Path(__file__), ROOT/"research/custody/ledger.py",
                           ROOT/"workstreams/reviewer/proto001/rules.py")},
        "started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "official_test_identities": args.include_test_identities, "labels_decoded": 0,
        "model_calls": 0, "scored_examples": 0, "namespaces": namespaces,
        "scope": "Exact pixel matches within each namespace. Higher-level image subject identifiers are unavailable.",
    }
    write_json(args.output / "vision-manifest.json", manifest)
    print(json.dumps({k: s["selected"] for k, s in namespaces.items()}))


if __name__ == "__main__":
    main()
