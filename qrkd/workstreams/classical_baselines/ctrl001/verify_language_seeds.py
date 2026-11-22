"""Check the seeded draws in the completed non-production W2 fixture."""

import argparse
from hashlib import sha256 as hash_bytes
from itertools import permutations
import json
import os
from pathlib import Path
import random
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch

from qrkd.cli import sha256
from qrkd.comparative_vision import bind_cpu, read_json, write_json


def independent_seed(study, namespace, stream, step=0):
    payload = json.dumps([study, namespace, stream, step], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hash_bytes(payload).digest()[:8], "big")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    args = ap.parse_args()
    cfg = read_json(ROOT / "configs/experiments/ctrl001_language_fixture.json")
    generic = read_json(ROOT / "configs/experiments/ctrl001_prep.json")
    runtime = bind_cpu(cfg["runtime"]["cpu_logical"])
    receipt = read_json(args.raw / "receipt.json")
    bank = read_json(args.raw / "fit-bank.json")
    outputs = read_json(args.raw / "readout.json")["controls"]
    cases = {row["method"]: row for row in outputs["cases"]}
    study = cfg["packet"]
    seed = cfg["input"]["base_paired_seed"]
    step = cfg["input"]["fixture_step"]

    options = [p for p in permutations((0, 1, 2, 3)) if all(i != value for i,value in enumerate(p))]
    perm_seed = independent_seed(study, seed, generic["controls"]["permuted_item"]["seed_stream"], step)
    observed_perm = cases["permuted_item"]["method_metadata"]["item_permutation"]
    if list(random.Random(perm_seed).choice(options)) != observed_perm:
        raise ValueError("Independent typed whole-bank permutation replay changed")
    normal_seed = independent_seed(study, seed, generic["controls"]["matched_gaussian"]["seed_stream"], step)
    normals = torch.randn((10,), dtype=torch.float64, generator=torch.Generator().manual_seed(normal_seed))
    mean = torch.tensor(bank["mean_fp64"], dtype=torch.float64)
    factor = torch.tensor(bank["factor_fp64"], dtype=torch.float64)
    generated = mean + factor @ normals
    observed = cases["matched_gaussian"]["method_metadata"]
    if generated.tolist() != observed["raw_canonical_values"] or normal_seed != observed["stream_seed"]:
        raise ValueError("Independent Gaussian vector rewind changed")
    random_seed = independent_seed(study, cfg["diagnostic"]["random_teacher_seed_namespace"],
                                   generic["controls"]["fixed_random_teacher"]["seed_stream"])
    if random_seed != receipt["models"]["random"]["seed"]:
        raise ValueError("Random teacher is outside its independent seed namespace")
    indices = outputs["repeat_covariance_ordinals"]
    covariance = outputs["ordered_target_covariance"]
    if indices[0] != indices[2] or covariance[0] != covariance[2] or any(row[0] != row[2] for row in covariance):
        raise ValueError("Independent ordered covariance receipt misses exact shared repeated occurrences")
    result = {"runtime": runtime, "code_sha256": sha256(Path(__file__)), "fixture_receipt_sha256": sha256(
              args.raw / "receipt.json"), "exact_recorded_PERM": True, "exact_recorded_GAUSS": True,
              "exact_random_teacher_seed": True, "exact_duplicate_covariance": True}
    write_json(args.raw / "seed-replay.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
