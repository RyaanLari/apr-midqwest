"""Independently replay registered REP-001 training identities and tuple draws."""
from __future__ import annotations

import argparse
from itertools import permutations, product
import hashlib
import json
from pathlib import Path
import random

import torch


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(config, train, epochs):
    width = config["batch_size"]
    available = len(train) // width
    rng = torch.Generator().manual_seed(config["order_seed"])
    pair_rng = random.Random(config["pair_seed"])
    teacher = config["role"] == "teacher"
    sampling = config["sampling"]
    groups = width // sampling["group_size"]
    pair_space = list(product(range(groups), repeat=2))
    distance_space = list(permutations(range(width), 2))
    angle_space = list(permutations(range(width), 3))
    state = bytes(32)
    step = 0
    for row in epochs:
        assert row["epoch"] == step // available + 1
        epoch_order = torch.randperm(len(train), generator=rng).tolist()
        for begin in range(0, len(train), width):
            selected = [train[index] for index in epoch_order[begin:begin+width]]
            draw = None
            if not teacher:
                draw = {
                    "quantum": [pair_space[i] for i in pair_rng.sample(range(len(pair_space)), sampling["quantum_pairs"])],
                    "distance": [distance_space[i] for i in pair_rng.sample(range(len(distance_space)), sampling["rkd_pairs"])],
                    "angle": [angle_space[i] for i in pair_rng.sample(range(len(angle_space)), sampling["rkd_triplets"])],
                }
            step += 1
            payload = hashlib.sha256(compact({"step":step, "ids":selected, "draw":draw})).digest()
            state = hashlib.sha256(state + payload).digest()
        assert step == row["step"] and row["train_examples"] == len(train)
        if state.hex() != row["draw_digest"]:
            raise ValueError(f"Independent batch/tuple replay mismatch at epoch {row['epoch']}.")
    return {"last_step":step, "draw_digest":state.hex(), "epochs":len(epochs)}


def run(path):
    config = load(path / "resolved_config.json")
    data = load(path / "dataset.json")
    split = data["split"]
    assert sorted(split["train"]) == split["train"] and sorted(split["dev"]) == split["dev"]
    combined = set(split["train"]) | set(split["dev"])
    assert combined == set(range(data["count"])) and len(combined) == len(split["train"]) + len(split["dev"])
    result = digest(config, split["train"], load(path / "epochs.json"))
    return {"trial_id":config["trial_id"], "role":config["role"], "dataset":config["dataset"],
            "student_seed":config["student_seed"], "initial_and_split_available":True, **result}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trials", type=Path, nargs="+")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    output = [run(path) for path in args.trials]
    seed_groups = {}
    for row in output:
        if row["role"] == "student":
            key = (row["dataset"], row["student_seed"], row["epochs"])
            recorded = seed_groups.setdefault(key, row["draw_digest"])
            if recorded != row["draw_digest"]:
                raise ValueError(f"Student arms have unmatched completed-epoch draws: {key}")
    with args.output.open("x", encoding="utf-8") as target:
        json.dump({"audit":"independent eager permutations, SHA-256 batch and draw stream", "trials":output},
                  target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
