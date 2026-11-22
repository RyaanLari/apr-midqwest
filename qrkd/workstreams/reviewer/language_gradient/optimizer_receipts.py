"""Verify the signed coordinate witnesses against the four archived AdamW checkpoints."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess

import torch


MANIFEST = "f66e339b3b9a8f4d91455fc739e4de1533c9ab33c44b1702cfc7e2ce825cdcd9"
SELECTION = "f354171ea2551e90933caf8597f470b1a160b599:state/language_wave.json"
FIELDS = ("gradient", "actual_adamw_base_vs_delta", "ideal_adamw_base_vs_delta")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sums(case, field):
    summary = case["whole_model"][field]
    tensors = case["parameter_tensors"]
    a, b, dot = (math.fsum(t[field][key] for t in tensors)
                 for key in ("base_squares", "other_squares", "dot"))
    ratio = math.sqrt(b/a)
    cosine = dot/math.sqrt(a*b)
    for v, key in ((a, "base_squares"), (b, "other_squares"), (dot, "dot"),
                   (ratio, "norm_ratio"), (cosine, "cosine")):
        assert math.isclose(v, summary[key], rel_tol=2e-12, abs_tol=1e-21), (key, v, summary[key])
    for key in ("base_exact_zero", "other_exact_zero"):
        assert sum(int(t[field][key]) for t in tensors) == int(summary[key])
    return {"base_l2": math.sqrt(a), "other_l2": math.sqrt(b), "ratio": ratio, "cosine": cosine}


def virtual_steps(p, g, m, v, hyper):
    param = torch.nn.Parameter(p.clone())
    opt = torch.optim.AdamW([param], lr=hyper["lr"], betas=hyper["betas"], eps=hyper["eps"],
                            weight_decay=hyper["weight_decay"], foreach=False, fused=False)
    opt.state[param].update(step=torch.tensor(127.), exp_avg=m.clone(), exp_avg_sq=v.clone())
    param.grad = g.clone()
    opt.step()
    assert int(opt.state[param]["step"]) == 128
    return param.detach().double() - p.double()


def formula(p, g, m, v, hyper):
    b1, b2 = hyper["betas"]
    mhat = (b1*m + (1-b1)*g)/(1-b1**128)
    vhat = (b2*v + (1-b2)*g*g)/(1-b2**128)
    return -hyper["lr"] * (mhat/(math.sqrt(vhat)+hyper["eps"]) + hyper["weight_decay"]*p)


def witnesses(case, saved):
    student = saved["student"]
    assert student["transformer.wte.weight"].data_ptr() == student["lm_head.weight"].data_ptr()
    assert len(student) == 77
    hyper = saved["optimizer"]["param_groups"][0]
    assert [hyper["lr"], list(hyper["betas"]), hyper["eps"], hyper["weight_decay"]] == [5e-5, [.9,.999], 1e-8, .01]
    table = []
    names = [n for n in student if n != "lm_head.weight"]
    for name, row, index in zip(names, case["parameter_tensors"], hyper["params"], strict=True):
        assert name == row["name"] and list(student[name].shape) == row["shape"]
        moment = saved["optimizer"]["state"][index]
        assert int(moment["step"]) == 127
        for key in ("max_relation_coordinate", "max_fp32_step_difference_coordinate"):
            witness = row[key]
            recorded = witness.get("optimizer", witness)
            offset = witness["offset"]
            values = [student[name].view(-1)[offset].item(), moment["exp_avg"].view(-1)[offset].item(),
                      moment["exp_avg_sq"].view(-1)[offset].item()]
            assert values == [witness["parameter"], recorded["saved_m"], recorded["saved_v"]]
            assert recorded["saved_step"] == 127 and not row["relation_autograd_unused"]
            table.append((*values, witness["base"], witness["relation"], witness["combined_float32"], recorded))
    p, m, v, base, relation, plus = [torch.tensor([row[i] for row in table], dtype=torch.float32)
                                     for i in range(6)]
    assert torch.equal(base+relation, plus)
    max32 = max64 = 0.
    for label, gradient in (("base", base), ("combined", plus)):
        deltas = virtual_steps(p, gradient, m, v, hyper)
        for i, (weight, first, second, bg, rg, _, record) in enumerate(table):
            exact = formula(weight, bg if label == "base" else bg + rg, first, second, hyper)
            max32 = max(max32, abs(deltas[i].item() - record[f"fp32_{label}_delta"]))
            max64 = max(max64, abs(exact - record[f"fp64_{label}_delta"]))
    assert max32 == 0. and max64 < 1e-16, (max32, max64)
    return {"witnesses": len(table), "max_fp32_abs": max32, "max_fp64_abs": max64,
            "hypothetical_updates": 2, "step_after": 128}


def inspect(raw):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = json.loads((raw/"manifest.json").read_bytes())
    assert sha(raw/"manifest.json") == MANIFEST and len(manifest["artifacts"]) == 11
    rows = {}
    last_checkpoint = None
    saved = None
    for key, meta in sorted(manifest["artifacts"].items()):
        path = raw/key
        assert path.stat().st_size == meta["bytes"] and sha(path) == meta["sha256"]
        if key == "setup.json":
            continue
        case = json.loads(path.read_bytes())
        params = case["parameter_tensors"]
        assert len({p["name"] for p in params}) == 76 and sum(p["parameter_count"] for p in params) == 30339456
        assert all(not p["relation_autograd_unused"] for p in params)
        assert sum(p["name"] == "transformer.wte.weight" for p in params) == 1
        assert all(p["name"] != "lm_head.weight" for p in params)
        row = {"case_sha256": meta["sha256"], "gradient": sums(case, FIELDS[0])}
        if not key.startswith("initialization"):
            checkpoint = Path(case["checkpoint"]["checkpoint_path"])
            if checkpoint != last_checkpoint:
                assert sha(checkpoint) == case["checkpoint"]["checkpoint_sha256"]
                saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
                last_checkpoint = checkpoint
            row["checkpoint_sha256"] = case["checkpoint"]["checkpoint_sha256"]
            for field in FIELDS[1:]:
                row[field] = sums(case, field)
            row["signed_coordinates"] = witnesses(case, saved)
        rows[key] = row
    selection_blob = subprocess.check_output(["git", "show", SELECTION])
    sel = json.loads(selection_blob)["factor_selection"]
    ratios = [rows[k["path"]]["gradient"]["ratio"] for k in sel["evidence"]]
    assert median(ratios) < .01 and min(ratios) > 0
    grid = [{"lambda": x, "median": median(ratios)*(x/.025), "max": max(ratios)*(x/.025)}
            for x in sel["candidates"]]
    selected = next(x["lambda"] for x in grid if x["median"] >= .01 and x["max"] <= .10)
    assert selected == sel["selected_lambda"] == 4
    for got, logged in zip(grid, sel["candidate_predictions"], strict=True):
        assert got["lambda"] == logged["lambda"]
        assert math.isclose(got["median"], logged["median_predicted"], rel_tol=1e-14)
        assert math.isclose(got["max"], logged["maximum_predicted"], rel_tol=1e-14)
    return {"manifest_sha256": MANIFEST, "selection_git_blob_sha256": hashlib.sha256(selection_blob).hexdigest(),
            "cases": rows, "candidate_grid": grid, "selected": selected, "torch": torch.__version__}


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("raw", type=Path)
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    result = inspect(args.raw)
    args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode())
