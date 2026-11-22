"""Verify compact GRAD-LM-01 receipts and bind local raw files without loading models."""

import argparse
import hashlib
import json
import math
from pathlib import Path

SEEDS = (104729, 104759)
FAMILIES = ("ordinary_kd", "trig_r1")
THREAD = "01a20188-578d-7c50-9e0a-8b861cdf3f46"


def read(path):
    return json.loads(path.read_bytes())


def file(path):
    data = path.read_bytes()
    return {"path": path.as_posix(), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-15), (a,b)


def layer_key(name):
    if name.startswith("transformer.h."):
        return f"block_{name.split('.')[2]}"
    if name.startswith("transformer.wte."):
        return "tied_token_embedding_lm_head"
    if name.startswith("transformer.wpe."):
        return "position_embedding"
    assert name.startswith("transformer.ln_f.")
    return "final_layer_norm"


def verify_aggregates(tensors, report):
    assert sum(r["parameter_count"] for r in tensors) == report["parameters"]
    assert len(tensors) == report["tensor_count"]
    for k in ("gradient", "actual_adamw_base_vs_delta", "ideal_adamw_base_vs_delta"):
        if k not in report:
            continue
        obj = report[k]
        sum_fields = ["base_squares", "other_squares", "dot", "base_exact_zero", "other_exact_zero"]
        if k != "gradient":
            sum_fields += ["combined_squares", "base_dot_combined"]
        for field in sum_fields:
            close(math.fsum(x[k][field] for x in tensors), obj[field])
        for prefix in ("base", "other"):
            close(obj[f"{prefix}_norm"], math.sqrt(obj[f"{prefix}_squares"]))
        if obj["base_norm"] and obj["other_norm"]:
            close(obj["norm_ratio"], obj["other_norm"]/obj["base_norm"])
            close(obj["cosine"], obj["dot"]/(obj["base_norm"] * obj["other_norm"]))


def verify_case(row):
    seen = set()
    targets = []
    for window in row["registered_windows"]:
        assert window["document_id"].startswith("wikitext2:train:")
        assert window["start"] < window["first_owned"] < window["end"]
        owners = [(window["epoch"], window["document_id"], i)
                  for i in range(window["first_owned"], window["end"])]
        assert not seen.intersection(owners)
        seen.update(owners)
        targets.extend(owners)
    assert len(targets) == row["losses"]["owned_targets"] and len(row["registered_windows"]) == 4
    rel = row["losses"]["first_row_relation"]
    assert rel["semantic"]["pairs"] == [[0,1],[1,2],[0,1],[2,3]]
    assert math.isclose(rel["weighted_huber"], .025 * rel["raw_huber"], rel_tol=1.2e-7)
    tensors = row["parameter_tensors"]
    names = {r["name"] for r in tensors}
    assert len(tensors) == len(names) == 76 and "lm_head.weight" not in names
    assert "transformer.wte.weight" in names and row["whole_model"]["parameters"] == 30339456
    verify_aggregates(tensors, row["whole_model"])
    for layer, obj in row["layers"].items():
        verify_aggregates([r for r in tensors if layer_key(r["name"]) == layer], obj)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw_run", "checkpoint_inventory", "precision_audit", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run = read(args.raw_run / "manifest.json")
    records = [file(args.raw_run / "manifest.json")]
    cases = {}
    for name, manifest in run["artifacts"].items():
        path = args.raw_run / name
        identity = file(path)
        assert all(identity[k] == manifest[k] for k in ("bytes", "sha256"))
        records.append(identity)
        if name == "setup.json":
            continue
        row = read(path)
        verify_case(row)
        result = row["whole_model"]
        grad = result["gradient"]
        key = name.removesuffix(".json")
        for field in ("base_norm", "other_norm", "norm_ratio", "cosine"):
            assert math.isfinite(grad[field])
        cases[key] = {"state": row["state"], "seed": row["seed"], "batch": row["fit_batch_one_based"],
                      "owned_targets": row["losses"]["owned_targets"], "weighted_gradient": grad,
                      "actual_adamw": result.get("actual_adamw_base_vs_delta"),
                      "ideal_adamw": result.get("ideal_adamw_base_vs_delta")}
    expected = {f"{arm}-{seed}-{batch}" for arm in FAMILIES for seed in SEEDS for batch in ("first", "terminal")}
    expected |= {f"initialization-{seed}-first" for seed in SEEDS}
    assert set(cases) == expected and run["cases"] == len(cases)
    inv = read(args.checkpoint_inventory)["checkpoints"]
    assert {(r["family"], r["seed"]) for r in inv} == {(a, s) for a in FAMILIES for s in SEEDS}
    assert all(not r["gradient_payload_paths"] and r["tied_input_output_storage"] and
               r["adamw_parameter_state_count"] == 76 and r["adamw_step_range"] == [127.0,127.0] and
               r["optimizer_updates_applied"] == r["step"] == 127 for r in inv)
    precision = read(args.precision_audit)
    assert {r["seed"] for r in precision["anchors"]} == set(SEEDS)
    for r in precision["anchors"]:
        g = cases[f"ordinary_kd-{r['seed']}-first"]["weighted_gradient"]
        close(r["base"]["l2_norm"], g["base_norm"])
        close(r["weighted_relation"]["l2_norm"], g["other_norm"])
        assert r["base"]["exact_zero"] == g["base_exact_zero"]
        assert r["weighted_relation"]["exact_zero"] == g["other_exact_zero"]
    proof = {
        "task": "GRAD-LM-01", "worker_thread": THREAD, "source_commit": run["source_commit"],
        "precision_audit_commit": precision["source_commit"], "phase": "fit-batch offline replay",
        "inventory": file(args.checkpoint_inventory), "raw": records, "precision_audit": file(args.precision_audit),
        "inventory_first_attempt": {"pid": 18516, "exit": 1, "cause": "Direct Python equality differed for an architecture serialization type",
                                    "corrected_by": "613ef4d"},
        "main_run": {"pid": run["pid"], "affinity": run["affinity"], "wall_s": run["wall_seconds"],
                     "started_utc": run["started_utc"], "end_utc": run["end_utc"], "exit_code": 0},
        "cases": cases,
        "historical_gradient_payloads_available": False,
        "official_or_development_score_access": False, "training_updates": 0,
    }
    args.output.write_text(json.dumps(proof, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("verified", len(cases), "cases and", len(records)+2, "raw files")


if __name__ == "__main__":
    main()
