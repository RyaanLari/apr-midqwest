"""Expand the frozen REP-001 matrix into explicit, ordered per-trial configuration dictionaries."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/experiments/rep_vision_queue_v1.json"


def trials(config):
    def make(dataset, name, index):
        corpus = config["datasets"][dataset]
        teacher = name == "teacher"
        arm = config["arms"]["scratch" if teacher else name]
        seed = config["teacher_seed"] if teacher else config["student_seeds"][index]
        return {
            "trial_id": f"rep001-v1-{dataset}-{name}-{seed}", "protocol_id": config["protocol_id"],
            "name": name, "dataset": dataset, "role": "teacher" if teacher else "student",
            **{key: config[key] for key in ("device", "dtype", "batch_size", "epochs", "optimizer",
                "lr", "betas", "eps", "weight_decay", "split_seed", "teacher_seed", "teacher_order_seed",
                "temperature", "huber_delta", "confirmation_access")},
            "train_count": corpus["train_count"], "dev_count": corpus["dev_count"],
            "student_seed": None if teacher else seed,
            "order_seed": config["teacher_order_seed"] if teacher else config["first_student_order_seed"] + index,
            "pair_seed": None if teacher else config["first_pair_seed"] + index,
            "weights": arm["weights"],
            "kernel": {**config["kernel"], "repetitions": arm["repetitions"]},
            "sampling": {**config["sampling"], "quantum_pairs": corpus["quantum_pairs"]},
        }
    for dataset in config["datasets"]:
        yield make(dataset, "teacher", None)
    for stage in config["student_stages"]:
        for index in stage["seed_indices"]:
            for name in stage["arms"]:
                for dataset in config["datasets"]:
                    yield make(dataset, name, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trial", help="Print one complete job configuration")
    group.add_argument("--all", action="store_true", help="Print all complete configurations as a JSON array")
    args = parser.parse_args()
    jobs = list(trials(json.loads(CONFIG.read_text(encoding="utf-8"))))
    if args.trial:
        matches = [job for job in jobs if job["trial_id"] == args.trial]
        if len(matches) != 1:
            parser.error("Unknown frozen trial ID")
        print(json.dumps(matches[0], indent=2))
    elif args.all:
        print(json.dumps(jobs, indent=2))
    else:
        print("\n".join(job["trial_id"] for job in jobs))
