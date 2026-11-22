"""Audit retained arrays and validation locks without retraining or selecting on test data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ext003_s1"))
from maps import classical_features


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit(folder):
    run = read(folder / "run.json")
    assert {p.name for p in folder.iterdir()} == {"run.json", *run["artifact_sha256"]}
    for name, digest in run["artifact_sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    cfg = read(Path("configs/experiments/ext003_s1.json"))
    worst_label, worst_score, score_count = 0.0, 0.0, 0
    for seed in cfg["seeds"]:
        metrics = read(folder / f"metrics_{seed}.json")
        lock = folder / f"selection_{seed}.json"
        assert metrics["checks"]["selection_sha256_before_reserved"] == hashlib.sha256(lock.read_bytes()).hexdigest()
        choices = read(lock)
        with np.load(folder / f"arrays_{seed}.npz", allow_pickle=False) as arrays:
            groups = {s: arrays["x_" + s] for s in cfg["split_sizes"]}
            assert all(x.shape == (cfg["split_sizes"][s], 8) for s, x in groups.items())
            joined = np.concatenate(list(groups.values()))
            assert len(np.unique(joined, axis=0)) == len(joined)
            anchors = classical_features(groups["anchors"])
            for s in ("train", "validation", "reserved"):
                public = classical_features(groups[s])
                target = lambda t: arrays[f"y_{s}_{t}"]
                labels = {"linear": public["angles"] @ arrays["weights_linear"]}
                for t, sim in (("fidelity", "SIM-F"), ("local", "SIM-HS")):
                    labels[t] = (public[sim] @ anchors[sim].T) @ arrays["weights_" + t]
                labels["shuffled"] = target("fidelity")[arrays["perm_" + s]]
                tag = {"train": 17, "validation": 23, "reserved": 37}[s]
                random_stream = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, tag, 73])))
                labels["random"] = random_stream.normal(size=len(groups[s]))
                for t, reconstructed in labels.items():
                    worst_label = max(worst_label, float(np.max(np.abs(reconstructed - target(t)))))
            for t in cfg["targets"]:
                truth = arrays["y_reserved_" + t]
                train_y = arrays["y_train_" + t]
                for f in cfg["generic"] + cfg["registered"] + cfg["classical_exact"]:
                    h = choices["train_validation_history"][f][t]
                    scorelist = [m["validation_rmse"] for m in h]
                    assert choices["selected_indices"][f][t] == int(np.argmin(scorelist))
                    pred = arrays[f"prediction_{f}_{t}"]
                    recomputed = np.sqrt(np.mean((pred - truth)**2)) / train_y.std()
                    worst_score = max(worst_score, abs(recomputed - metrics["scores"][f][t]))
                    score_count += 1
                for portfolio, families in (("GENERIC-SELECTED", cfg["generic"]), ("REG-SELECTED", cfg["registered"])):
                    best = min(families, key=lambda f: min(m["validation_rmse"] for m in choices["train_validation_history"][f][t]))
                    assert choices["portfolio"][portfolio][t] == best
                    assert metrics["scores"][portfolio][t] == metrics["scores"][best][t]
    assert worst_label < 1e-12 and worst_score < 1e-12
    print(json.dumps({"verified_sha256_entries": len(run["artifact_sha256"]), "scores_recomputed": score_count,
                      "max_label_error": worst_label, "max_score_error": worst_score,
                      "selection": "all per-family hyperparameters and portfolio locks verified",
                      "numpy": np.__version__}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
