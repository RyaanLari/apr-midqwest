"""Reconstruct label-blind development groups. Accept only the training partition of each source."""
import argparse
import bz2
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONFIG = json.loads((ROOT / "configs/experiments/ext004_preparation.json").read_bytes())
CUSTODY = {
    "pixels": ("rep001-v1-training-groups-20261122/mnist-official-train-sha256.bin",
               "03a8a048601ebb4610dcd79cd759c718bed893982a4c153c4f33a41885101c0b"),
    "base": ("proto001-group-ledger-v1/vision/mnist.selected.json",
             "42109adcb73b8ecde9f64cd467174061681b3e68612d2f9a4035586f00e99e72"),
    "bank": ("BANK-001-B1-MNIST-20261122/manifest.json", CONFIG["bank_manifest"]),
    "ext006": ("EXT-006-R1-20261122/capture.json",
               "83aec03505cffcd38956175d54b34ddb741abb45213ac1c8c9ba4c780e73b300"),
    "teacher": ("train-001-t1-mnist-fixed/dataset.json", "ebd772c38367adf7b341b42ccfda32a4ceeca814fd4ce1e1473d457a6c940fa0")
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rank(salt, namespace, group):
    return sha(json.dumps([salt, namespace, group], separators=(",", ":")).encode())


def select(eligible, n, salt, namespace):
    if len(eligible) < n:
        raise ValueError("Insufficient reserved components")
    ordered = sorted(eligible, key=lambda g: (rank(salt, namespace, g), g))
    return [{"group": g, "rows": eligible[g]} for g in ordered[:n]]


def mnist(artifacts):
    raw = {}
    hashes = {}
    for name, (path, expected) in CUSTODY.items():
        data = (artifacts / path).read_bytes()
        hashes[name] = sha(data)
        if expected is not None and hashes[name] != expected:
            raise ValueError(f"Changed {name} accession")
        raw[name] = data if name == "pixels" else json.loads(data)
    pixels = raw["pixels"]
    assert len(pixels) == 60000 * 32
    groups = [pixels[i:i+32].hex() for i in range(0, len(pixels), 32)]
    assert len(set(groups)) == len(groups)
    bank = set().union(*(v["group_hashes"] for v in raw["bank"]["cohorts"].values()))
    bank_idx = [i for i in range(len(groups)) if sha(f"mnist/train/{i:05d}".encode()) in bank]
    assert len(bank_idx) == len(bank) == 1408
    exclusions = {
        "BANK": bank_idx, "BASE_fit": raw["base"]["train"], "BASE_dev": raw["base"]["dev"],
        "T1_fit": raw["teacher"]["train"], "T1_dev": raw["teacher"]["dev"],
        "EXT006": [r["idx"] for c in raw["ext006"]["cells"].values() for r in c["rows"]]
    }
    excluded = set().union(*exclusions.values())
    pools = {"fit": {}, "development": {}}
    for i, g in enumerate(groups):
        if i in excluded:
            continue
        u = int(rank("qrkd-PROTO001-v1-dev-groups", "mnist", g)[:8], 16)
        tag = "fit" if (10000 * u) // (2**32) < 9000 else "development"
        pools[tag][g] = [i]
    ledger = {t: select(pool, CONFIG["fit_groups" if t == "fit" else "mnist_development_groups"],
                        "EXT004-PREP-D1-" + t, "mnist",) for t, pool in pools.items()}
    details = {"input_sha256": hashes, "prior_component_counts": {k: len(set(v)) for k,v in exclusions.items()},
               "prior_union": len(excluded), "eligible": {k:len(v) for k,v in pools.items()},
               "REP_allocation_previously_enrolled": len(groups)}
    return ledger, details, set(groups)


def usps(blob, mnist_groups):
    if hashlib.md5(blob).hexdigest() != CONFIG["usps_train_md5"]:
        raise ValueError("USPS train archive checksum mismatch")
    pools = {}
    positions = np.arange(28) * 16 // 28
    rows = bz2.decompress(blob).splitlines()
    assert len(rows) == 7291
    overlaps = 0
    for i, row in enumerate(rows):
        # Deliberately discard the first (label) field without decoding its value.
        fields = row.split()[1:]
        indices, values = zip(*(v.split(b":", 1) for v in fields))
        assert tuple(map(int, indices)) == tuple(range(1, 257))
        x = np.array(values, np.float32).reshape(16, 16)
        assert np.isfinite(x).all() and x.min() >= -1 and x.max() <= 1
        image = ((x + 1) / 2 * 255).astype(np.uint8)
        component = sha(image[positions[:, None], positions].tobytes())
        if component in mnist_groups:
            overlaps += 1
        else:
            pools.setdefault(component, []).append(i)
    chosen = select(pools, CONFIG["usps_conditional_groups"], "EXT004-PREP-D1-conditional", "usps")
    return chosen, {"archive_bytes": len(blob), "archive_sha256": sha(blob), "source_rows": len(rows),
                    "eligible_unique_components": len(pools), "cross_source_exact_overlap_rows": overlaps,
                    "selected_groups": len(chosen), "selected_rows": sum(len(c["rows"]) for c in chosen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--usps-archive", type=Path, help="Optional local copy of the pinned training file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ledger, details, groups = mnist(args.artifacts)
    if args.usps_archive:
        archive = args.usps_archive.read_bytes()
    else:
        with urllib.request.urlopen(CONFIG["usps_train_url"], timeout=90) as stream:
            archive = stream.read()
    ledger["usps_conditional"], details["usps"] = usps(archive, groups)
    details["ledger_sha256"] = sha(json.dumps(ledger, sort_keys=True, separators=(",", ":")).encode())
    if args.out.exists():
        raise ValueError("Use a new output file")
    args.out.write_text(json.dumps({"summary": details, "components": ledger}, separators=(",", ":")) + "\n",
                        encoding="utf-8", newline="\n")
    print(json.dumps(details, indent=2))
