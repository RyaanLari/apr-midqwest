"""Materialize the registered source-reproduction recipes without loading a model."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "configs/experiments/rep002_language_l1.json"
P = json.loads(PROTOCOL.read_bytes())


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def immutable(path, value):
    path = Path(path)
    data = encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Existing immutable record differs: {path}")
    return hashlib.sha256(data).hexdigest()


def jobs():
    for seed in P["paired_seeds"]:
        for arm in P["arm_order"]:
            for corpus in P["corpus_order"]:
                cfg = dict(P["base_config"], **P["arms"][arm], seed=seed, corpus=corpus)
                yield f"rep002-l1-{corpus}-{arm}-{seed}", arm, cfg


def emit(directory):
    entries = []
    for name, arm, cfg in jobs():
        entries.append({"id": name, "arm": arm, "seed": cfg["seed"], "corpus": cfg["corpus"],
                        "configuration_sha256": immutable(directory / "configs" / (name+".json"), cfg)})
    if len(set(x["id"] for x in entries)) != 165:
        raise ValueError("Unexpected panel")
    manifest = {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "jobs": entries, "teacher": P["teacher"],
                "development_teacher_endpoints": P["corpus_order"], "official_release": False}
    immutable(directory / "queue.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=Path, required=True)
    args = parser.parse_args()
    print(len(emit(args.emit)["jobs"]), sha(args.emit / "queue.json"))
