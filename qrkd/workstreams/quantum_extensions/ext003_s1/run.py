"""Replay the preregistered EXT-003-S1 synthetic study from its repository root."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from fit import head_gradient_check, predict, sweep
from maps import derivative_check, kernel, normalize, pairdist2, public_features, teacher_features, teacher_labels

CONFIG = Path("configs/experiments/ext003_s1.json")
SOURCE = Path("workstreams/quantum_extensions/ext003_s1")
SPLIT_TAG = {"anchors": 11, "train": 17, "validation": 23, "reserved": 37}
MATCHES = {"YZ-F": "SIM-F", "YZ-HS": "SIM-HS"}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stream(seed, *tags):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *tags])))


def raw_rows(seed, name, cfg):
    bound = cfg["raw_uniform_bound"]
    return stream(seed, SPLIT_TAG[name]).uniform(
        -bound, bound, size=(cfg["split_sizes"][name], cfg["raw_width"])
    )


def check_rows(splits):
    seen = set()
    for rows in splits.values():
        if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
            raise ValueError("Invalid public input schema")
        for row in rows:
            key = row.tobytes()
            if key in seen:
                raise ValueError("Duplicate input within/between data partitions")
            seen.add(key)


def leakage_guards(splits, reserved, reserved_y):
    poisoned = reserved.copy()
    poisoned[0] = splits["train"][0]
    for bad, expected in ((poisoned, "Duplicate"), (np.column_stack((reserved, reserved_y)), "Invalid")):
        try:
            check_rows({**splits, "reserved": bad})
        except ValueError as error:
            assert str(error).startswith(expected)
        else:
            raise AssertionError("Deliberate leakage escaped the guard")


def teacher_weights(seed):
    result = {}
    for target, size, tag in (("linear", 8, 101), ("fidelity", 12, 103), ("local", 12, 107)):
        w = stream(seed, tag).normal(size=size)
        if target != "linear":
            w -= w.mean()
        result[target] = w / np.linalg.norm(w)
    return result


def labels(rows, split, seed, teacher, anchors, weights):
    f, local = teacher_labels(teacher_features(rows, teacher), anchors, weights)
    permutation = stream(seed, SPLIT_TAG[split], 71).permutation(len(rows))
    reindex = np.empty_like(permutation)
    reindex[permutation] = np.roll(permutation, 1)
    assert np.all(reindex != np.arange(len(rows)))
    random_y = stream(seed, SPLIT_TAG[split], 73).normal(size=len(rows))
    return {"linear": normalize(rows) @ weights["linear"], "fidelity": f, "local": local,
            "shuffled": f[reindex], "random": random_y}, reindex


@contextmanager
def duration(timings, stage):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] += time.perf_counter() - start


def cross_blocks(family, rows, refs, median):
    return {key: kernel(family, rows, ref, median) for key, ref in refs.items()}


def nrmse(values, y, train_sd):
    return float(np.sqrt(np.mean((values - y)**2)) / train_sd)


def run_seed(seed, cfg, methods, out):
    timings = defaultdict(float)
    targets = cfg["targets"]
    families = cfg["generic"] + cfg["registered"] + cfg["classical_exact"]
    original = {name: raw_rows(seed, name, cfg) for name in ("anchors", "train", "validation")}
    check_rows(original)
    weights = teacher_weights(seed)
    arrays = {f"weights_{name}": value for name, value in weights.items()}
    with duration(timings, "teacher_data_and_labels"):
        teacher_anchors = teacher_features(original["anchors"], methods["YZ-F"])
        y, perm_t = labels(original["train"], "train", seed, methods["YZ-F"], teacher_anchors, weights)
        v, perm_v = labels(original["validation"], "validation", seed, methods["YZ-F"], teacher_anchors, weights)
    arrays.update(perm_train=perm_t, perm_validation=perm_v)
    with duration(timings, "public_features_all_families"):
        feature = {k: public_features(raw, methods) for k, raw in original.items()}
    refs = {"landmarks": feature["anchors"], "train_kernel": feature["train"]}
    dist = pairdist2(feature["train"]["angles"], feature["train"]["angles"])
    median = float(np.median(np.sqrt(dist[np.triu_indices(len(dist), k=1)])))
    matrices, histories, fitted, chosen = {}, {}, {}, {}
    for family in families:
        with duration(timings, "public_kernel_blocks_" + family):
            matrices[family] = {s: cross_blocks(family, feature[s], refs, median)
                                for s in ("train", "validation")}
        histories[family], fitted[family], chosen[family] = {}, {}, {}
        with duration(timings, "fit_and_validation_" + family):
            for t in targets:
                history, heads, best = sweep(matrices[family]["train"], matrices[family]["validation"],
                                             y[t], v[t], cfg["lambdas"])
                histories[family][t], fitted[family][t], chosen[family][t] = history, heads, best
    def validation_score(family, t):
        return histories[family][t][chosen[family][t]]["validation_rmse"]
    portfolio = {name: {t: min(cfg[group], key=lambda f: validation_score(f, t)) for t in targets}
                 for name, group in (("GENERIC-SELECTED", "generic"), ("REG-SELECTED", "registered"))}
    lock_path = out / f"selection_{seed}.json"
    write_json(lock_path, {"seed": seed, "selected_indices": chosen, "portfolio": portfolio,
                           "train_validation_history": histories})
    frozen_selection = sha(lock_path)

    # First creation of reserved examples occurs after the per-seed selection artifact exists.
    reserved = raw_rows(seed, "reserved", cfg)
    check_rows({**original, "reserved": reserved})
    with duration(timings, "teacher_data_and_labels"):
        z, perm_z = labels(reserved, "reserved", seed, methods["YZ-F"], teacher_anchors, weights)
    leakage_guards(original, reserved, z["fidelity"])
    with duration(timings, "public_features_all_families"):
        score_features = public_features(reserved, methods)
    arrays.update(**{"x_" + k: val for k, val in original.items()}, x_reserved=reserved, perm_reserved=perm_z)
    for split, values in (("train", y), ("validation", v), ("reserved", z)):
        arrays.update({f"y_{split}_{t}": values[t] for t in targets})
    stds = {t: float(np.std(y[t])) for t in targets}
    assert min(stds.values()) > 1e-8
    scores = {"TRAIN-MEAN": {t: nrmse(np.mean(y[t]), z[t], stds[t]) for t in targets}}
    for family in families:
        with duration(timings, "public_kernel_blocks_" + family):
            matrices[family]["reserved"] = cross_blocks(family, score_features, refs, median)
        scores[family] = {}
        with duration(timings, "reserved_predict_" + family):
            for t in targets:
                head = fitted[family][t][chosen[family][t]]
                yhat = predict(matrices[family]["reserved"][head["mode"]], head)
                arrays[f"prediction_{family}_{t}"] = yhat
                scores[family][t] = nrmse(yhat, z[t], stds[t])
    for name, winners in portfolio.items():
        scores[name] = {t: scores[winners[t]][t] for t in targets}

    checks = {"schema_and_overlap_guards_tripped": True, "selection_sha256_before_reserved": frozen_selection}
    assert sha(lock_path) == frozen_selection
    with duration(timings, "correctness_diagnostics"):
        checks["raw_direction"] = derivative_check(original["train"][0], original["train"][1], methods["YZ-F"])
        checks["coefficient_gradient"] = {
            f: head_gradient_check(matrices[f]["train"]["landmarks"], y[t])
            for f, t in (("YZ-F", "fidelity"), ("YZ-HS", "local"))
        }
        for f, sim in MATCHES.items():
            kernel_error = max(float(np.max(np.abs(a - matrices[sim][s][mode])))
                               for s, blocks in matrices[f].items() for mode, a in blocks.items())
            prediction_errors = []
            for t in targets:
                head = fitted[sim][t][chosen[f][t]]
                yhat = predict(matrices[sim]["reserved"][head["mode"]], head)
                prediction_errors.append(float(np.max(np.abs(yhat - arrays[f"prediction_{f}_{t}"])) / stds[t]))
            checks[f] = {"max_kernel_error": kernel_error, "max_matched_prediction_error_sd": max(prediction_errors)}
            assert kernel_error <= 1e-11 and max(prediction_errors) <= 1e-5
    with duration(timings, "raw_array_serialization"):
        np.savez_compressed(out / f"arrays_{seed}.npz", **arrays)
    n = sum(len(original[s]) for s in ("train", "validation")) + len(reserved)
    anchor_count, train_count = len(original["anchors"]), len(original["train"])
    counts = {
        "unique_rows": n, "shared_teacher_yz_state_preparations": n + anchor_count,
        "teacher_one_wire_marginal_extractions": 4 * (n + anchor_count),
        "teacher_pair_values_each_aligned_target": n * anchor_count,
        "linear_label_dot_products": n, "aligned_label_weighted_sums_each_target": n,
        "additional_teacher_calls_for_shuffled": 0, "independent_normal_labels": n,
        "fitting_label_counts_per_target": train_count, "selection_label_counts_per_target": len(original["validation"]),
        "reserved_scorer_label_counts_per_target": len(reserved), "learner_reserved_label_calls": 0,
        "public_method_pair_entries_each_family": n * (train_count + anchor_count),
        "public_registered_state_preparations_each_of_yy_and_shared_yz": n + anchor_count,
        "public_independent_kron_state_rows": n + anchor_count, "ridge_fits": len(families)*len(targets)*6,
        "reserved_predictions_per_target_per_family": len(reserved),
        "extra_single_example_prep_for_gradient_checks_reported_separately": True,
        "physical_qpu_shots": 0
    }
    return {"seed": seed, "train_target_sd": stds, "rbf_median_train_distance": median, "scores": scores,
            "selection": portfolio, "checks": checks, "counts": counts}, dict(timings)


def interval(values, critical):
    a = np.array(values, dtype=float)
    mean = float(a.mean())
    margin = float(critical * a.std(ddof=1) / np.sqrt(len(a)))
    return {"mean": mean, "lo": mean-margin, "hi": mean+margin}


def summarize(rows, cfg):
    def metric(method, target):
        return np.array([s["scores"][method][target] for s in rows])
    ci = lambda a: interval(a, cfg["t_critical"])
    means = {f: {t: ci(metric(f, t)) for t in cfg["targets"]} for f in rows[0]["scores"]}
    planted = {}
    for t, f in (("linear", "LINEAR"), ("fidelity", "YZ-F"), ("local", "YZ-HS")):
        effect = ci(metric("GENERIC-SELECTED", t) - metric(f, t))
        acc = means[f][t]
        planted[t] = {"designated": f, "nrmse": acc, "generic_minus_designated": effect,
                      "learnable": acc["hi"] < cfg["useful_nrmse"],
                      "advantage_over_generic_by_rule": effect["mean"] >= cfg["practical_difference"] and effect["lo"] > 0}
    nulls = {}
    for t in ("shuffled", "random"):
        nulls[t] = {}
        for f in ("REG-SELECTED", "GENERIC-SELECTED"):
            effect = ci(metric("TRAIN-MEAN", t) - metric(f, t))
            radius = cfg["negative_baseline_radius"]
            nulls[t][f] = {"mean_baseline_minus_method": effect,
                          "within_practical_null": effect["lo"] >= -radius and effect["hi"] <= radius}
    return {"mean_reserved_nrmse": means, "planted": planted, "nulls": nulls,
            "paired_cross_readout": {t: ci(metric("YZ-HS", t)-metric("YZ-F", t)) for t in ("fidelity", "local")},
            "max_kernel_error": max(r["checks"][f]["max_kernel_error"] for r in rows for f in MATCHES),
            "max_matched_prediction_error_sd": max(r["checks"][f]["max_matched_prediction_error_sd"] for r in rows for f in MATCHES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_output", type=Path)
    out = parser.parse_args().new_output
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError("Run from a clean identifiable commit")
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    registry = json.loads(Path(cfg["registry"]).read_text(encoding="utf-8-sig"))
    by_id = {m["id"]: m for m in registry["methods"]}
    methods = {name: by_id[mi] for name, mi in zip(cfg["registered"], cfg["registry_methods"])}
    started = datetime.now(timezone.utc)
    clock, cpu = time.perf_counter(), time.process_time()
    runs, timings = [], {}
    for seed in cfg["seeds"]:
        row, t = run_seed(seed, cfg, methods, out)
        runs.append(row)
        timings[seed] = t
        write_json(out / f"metrics_{seed}.json", row)
    summary = summarize(runs, cfg)
    write_json(out / "summary.json", summary)
    source_files = [CONFIG, Path(cfg["registry"]), Path("research/protocols/EXT-003-S1.md"),
                    Path("workstreams/quantum_extensions/check_ext001.py"), Path("src/qrkd/numerics.py"),
                    *sorted(SOURCE.glob("*.py"))]
    manifest = {"task": "EXT-003", "questions": cfg["questions"], "protocol": cfg["id"], "run_id": out.name,
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "dirty": dirty,
                "start_utc": started.isoformat(), "finish_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_wall_s": time.perf_counter()-clock, "process_cpu_s": time.process_time()-cpu,
                "pid": os.getpid(), "execution_status": "complete", "numpy": np.__version__, "python": sys.version,
                "platform": platform.platform(), "processor": platform.processor(), "numeric_threads": 1,
                "precision": "float64 / complex128", "measured_peak_memory": None, "physical_shots": 0,
                "command": [sys.executable, "-B", "-X", "utf8", *sys.argv], "timings_by_seed": timings,
                "input_sha256_working": {str(p): sha(p) for p in source_files},
                "artifact_sha256": {p.name: sha(p) for p in sorted(out.iterdir())},
                "data": "synthetic seed-local inputs only; no real data or model checkpoint"}
    write_json(out / "run.json", manifest)
    print(json.dumps({k: summary[k] for k in ("planted", "nulls", "max_matched_prediction_error_sd")}, indent=2))


if __name__ == "__main__":
    main()
