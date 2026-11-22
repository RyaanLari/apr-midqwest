"""Bind the corrected WikiText development packet to its source and P1 selections."""

import argparse
import json
from pathlib import Path

from .ledger import file_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    path = args.directory / "manifest.json"
    audit = json.loads(path.read_bytes())
    if audit["protocol"] != "SPEC-002-W2/P1":
        raise ValueError("Expected the corrected full-article protocol")
    namespace = audit["namespace"]
    for name, expected in namespace["files"].items():
        if file_hash(args.directory / name) != expected:
            raise ValueError(f"Corrected packet hash failed: {name}")
    for key, count in {"train":600, "dev":60, "test":60}.items():
        if audit["partitions"][key]["whole_articles"] != count:
            raise ValueError(f"Unexpected {key} article count")
    out = args.directory / "language-manifest.json"
    write_json(out, {"protocol": audit["protocol"], "namespaces": {"wikitext2": namespace},
                     "source_manifest_sha256": file_hash(path), "eligible_model_lanes": ["train", "dev"]})
    print(file_hash(out))


if __name__ == "__main__":
    main()
