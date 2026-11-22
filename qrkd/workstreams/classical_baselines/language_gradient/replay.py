"""Fit-only full-parameter gradient decomposition and frozen-state AdamW diagnostic."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0",
                  TOKENIZERS_PARALLELISM="false")

import psutil
import torch
from tokenizers import Tokenizer
from torch.optim.adamw import adamw
from transformers import GPT2Config, GPT2LMHeadModel

from inventory import ARMS, SEEDS, load_slot, read, sha, slot_path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd.comparative_design import digest, seed_for
from qrkd.comparative_language import ADAMW, load_lane, schedule_for
from qrkd.comparative_language_train import _hidden, _semantic_terms
from qrkd.language_training import collate, tiled_token_sums
from qrkd.training import model_digest

NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
FIT_SHA = "07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
MODEL_SHA = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
TOKENIZER_SHA = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
TRIAL = SimpleNamespace(family="trig_r1", scale=1.0)
CHUNK = 2**18
BETA = 0.5
WEIGHT = 0.025


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def setup(archive, ledger, model_root):
    provenance = archive / "retained-provenance" / "frozen-inputs.json"
    frozen = read(provenance)
    assert frozen["source_commit"] == NATIVE
    for path in ("src/qrkd/comparative_language_train.py", "src/qrkd/language_training.py",
                 "src/qrkd/features.py", "src/qrkd/baselines.py"):
        assert (ROOT / path).read_bytes().replace(b"\r\n", b"\n") == git("show", f"{NATIVE}:{path}"), path
    reg = json.loads(git("show", f"{NATIVE}:configs/experiments/base002_registration.json"))
    assert digest(reg) == frozen["registration_sha256"]
    spec = reg["native_training"]["language"]
    assert (spec["logical_rows"], spec["train_context"], spec["dropout"], spec["n_qubits"]) == (4, 128, 0, 4)
    assert sha(model_root / "model.safetensors") == MODEL_SHA
    assert sha(model_root / "tokenizer.json") == TOKENIZER_SHA == frozen["source"]["tokenizer_sha256"]
    assert sha(ledger / "wikitext2.train.jsonl") == FIT_SHA == frozen["train"]["payload_sha256"]
    tokenizer = Tokenizer.from_file(str(model_root / "tokenizer.json"))
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    corpus, _, fit = load_lane(ledger, "train", tokenizer, vocab=vocab)
    for field in ("release_sha256", "selected_sha256", "lane", "ids_sha256", "rows"):
        assert fit[field] == frozen["train"][field]
    schedules = {}
    for seed in SEEDS:
        batches, plan = schedule_for(corpus, reg, seed)
        historic = frozen["paired_schedules"][str(seed)]
        for field in ("schedule_sha256", "seeds_epoch_zero", "owned_tokens", "logical_updates", "scheduled_windows"):
            assert historic[field] == plan[field], field
        schedules[seed] = batches, plan
    teacher = GPT2LMHeadModel.from_pretrained(
        model_root, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=torch.float32, attn_implementation="sdpa",
    ).requires_grad_(False).eval()
    assert teacher.config.vocab_size == vocab and teacher.config.n_embd == 768
    return reg, teacher, schedules, {
        "run_provenance_sha256": sha(provenance), "registration_sha256": digest(reg),
        "native_commit": NATIVE, "teacher_weights_sha256": MODEL_SHA,
        "teacher_config_sha256": sha(model_root / "config.json"),
        "teacher_precision": "CPU float32", "tokenizer_sha256": TOKENIZER_SHA,
        "fit_train_payload_sha256": FIT_SHA, "fit_group_ledger_sha256": fit["release_sha256"],
    }


def make_student(identity, seed, reg, saved):
    cfg = GPT2Config.from_dict(identity["architecture"])
    cfg._attn_implementation = "sdpa"
    assert (cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab_size) == (6, 384, 6, 50257)
    assert (cfg.resid_pdrop, cfg.embd_pdrop, cfg.attn_pdrop) == (0, 0, 0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_for(reg["study_id"], seed, "initialization"))
        model = GPT2LMHeadModel(cfg).float()
    if saved is None:
        assert model_digest(model) == identity["initialization_sha256"], "Initialization tensor identity mismatch"
    else:
        model.load_state_dict(saved["student"], strict=True)
    assert model.transformer.wte.weight is model.lm_head.weight
    return model.train()


def compute(student, teacher, batch, reg, *, combined=False):
    """Accumulate the native objective per microbatch with a common full owned-token denominator."""
    spec = reg["native_training"]["language"]
    params = tuple(student.parameters())
    total = sum(window.owned for window in batch)
    base_grads = [None] * len(params)
    relation = None
    checks, ce_values, kd_values, input_tapes = [], [], [], []
    s = 0
    while s < len(batch):
        windows = batch[s:s+spec["microbatch_rows"]]
        ids, attention, mask = collate(windows, student.config.eos_token_id, torch.device("cpu"))
        mask_reference = [[w.first_target-w.start <= j+1 < len(w.ids) for j in range(ids.shape[1]-1)]
                          for w in windows]
        attention_reference = [[j < len(w.ids) for j in range(ids.shape[1])] for w in windows]
        assert mask.tolist() == mask_reference and attention.bool().tolist() == attention_reference
        assert int(mask.sum()) == sum(window.owned for window in windows)
        input_tapes.append(digest({"inputs": ids.tolist(), "attention": attention.tolist(), "mask": mask.tolist()}))
        with torch.no_grad():
            ht = _hidden(teacher, ids, attention)
        hs = _hidden(student, ids, attention)
        ce, kd = tiled_token_sums(student, teacher, hs, ht, ids, mask, tile=spec["head_tile_tokens"],
                                 temperature=2, kd=True)
        loss = ((1-BETA) * ce + BETA * kd) / total
        if s == 0:
            terms, semantic = _semantic_terms(hs, ht, windows[0], TRIAL, spec, reg["losses"], {})
            assert semantic["pairs"] == [(0, 1), (1, 2), (0, 1), (2, 3)]
            rel = WEIGHT * terms["relation"]
            checks.append({"semantic": semantic, "raw_huber": terms["relation"].item(), "weighted_huber": rel.item()})
            if combined:
                loss = loss + rel
            else:
                relation = torch.autograd.grad(rel, params, retain_graph=True, allow_unused=True)
        assert torch.isfinite(loss)
        partial = torch.autograd.grad(loss, params, allow_unused=True)
        for index, grad in enumerate(partial):
            if grad is not None:
                if base_grads[index] is None:
                    base_grads[index] = grad
                else:
                    base_grads[index].add_(grad)
        ce_values.append(ce.item())
        kd_values.append(kd.item())
        s += len(windows)
    assert all(grad is not None for grad in base_grads), "Some parameters absent from CE plus output KD graph"
    assert all(p.grad is None for p in teacher.parameters()) and all(p.grad is None for p in params)
    return base_grads, relation, {"owned_targets": total, "microbatch_input_and_mask_sha256": input_tapes,
                                  "base_ce": math.fsum(ce_values)/total, "base_T2_scaled_kl": math.fsum(kd_values)/total,
                                  "first_row_relation": checks[0]}


def dot(x, y):
    return torch.dot(x, y).item()


def pieces(data):
    ref = {k: math.fsum(row.get(k, 0) for row in data) for k in data[0]}
    bn, rn = math.sqrt(ref["base_squares"]), math.sqrt(ref["other_squares"])
    product = bn * rn
    return {**ref, "base_norm": bn, "other_norm": rn, "norm_ratio": rn / bn if bn else None,
            "cosine": max(-1.0, min(1.0, ref["dot"] / product)) if product else None}


def vector(x, y):
    assert x.dtype == y.dtype == torch.float64 and torch.isfinite(x).all() and torch.isfinite(y).all()
    return {"base_squares": dot(x, x), "other_squares": dot(y, y), "dot": dot(x, y),
            "base_exact_zero": int(x.numel() - torch.count_nonzero(x)),
            "other_exact_zero": int(y.numel() - torch.count_nonzero(y))}


def optimizer_slots(saved, named):
    opt = saved["optimizer"]
    assert len(opt["param_groups"]) == 1
    group = opt["param_groups"][0]
    assert all(group[name] == expected for name, expected in ADAMW.items())
    assert (group["maximize"], group["amsgrad"], group["capturable"], group["differentiable"]) == (False,)*4
    assert group["params"] == list(range(len(named))) and set(opt["state"]) == set(group["params"])
    for i, (_, param) in enumerate(named):
        slot = opt["state"][i]
        assert set(slot) == {"step", "exp_avg", "exp_avg_sq"}
        assert slot["step"].item() == saved["applied_updates"]
        assert all(slot[k].shape == param.shape and slot[k].dtype == torch.float32 for k in ("exp_avg", "exp_avg_sq"))
    return [(opt["state"][i], group) for i in group["params"]]


def actual_update(p, g, m, v, step, config):
    q = p.clone()
    adamw([q], [g], [m.clone()], [v.clone()], [], [step.clone()], foreach=False, fused=False,
          amsgrad=False, maximize=False, beta1=config["betas"][0], beta2=config["betas"][1],
          lr=config["lr"], weight_decay=config["weight_decay"], eps=config["eps"])
    return q.double() - p.double()


def ideal_update(p, g, m, v, step, config):
    beta1, beta2 = config["betas"]
    g = g.double()
    m = (beta1 * m.double() + (1-beta1) * g) / (1-beta1**step)
    v = (beta2 * v.double() + (1-beta2) * g.square()) / (1-beta2**step)
    return -config["lr"] * (config["weight_decay"] * p.double() + m/(v.sqrt()+config["eps"]))


def summarize_tensor(name, param, g, r, opt, combined):
    absent = r is None
    actual, ideal, stats, decomposition = [], [], [], []
    p = param.detach().reshape(-1)
    g = g.reshape(-1)
    r = torch.zeros_like(g) if absent else r.reshape(-1)
    coordinates = []
    measure = None
    for start in range(0, len(p), CHUNK):
        sl = slice(start, start+CHUNK)
        x, dx, w = g[sl], r[sl], p[sl]
        plus = x + dx
        xmax, idx = torch.max(dx.abs(), dim=0)
        j = idx.item()
        source = {"offset": start+j, "base": x[j].item(), "relation": dx[j].item(),
                  "combined_float32": plus[j].item(), "parameter": w[j].item()}
        row = vector(x.double(), dx.double())
        row["perturbed_coordinates_after_fp32_sum"] = int(torch.count_nonzero(plus != x))
        stats.append(row)
        if combined is not None:
            c = combined.reshape(-1)[sl].double()
            errors = plus.double() - c
            decomposition.append((dot(c, c), dot(errors, errors), errors.abs().max().item()))
        if opt is not None:
            state, hyper = opt
            m, v = (state[k].reshape(-1)[sl] for k in ("exp_avg", "exp_avg_sq"))
            step = state["step"]
            assert torch.isfinite(m).all() and torch.isfinite(v).all() and (v >= 0).all()
            fb = actual_update(w, x, m, v, step, hyper)
            fc = actual_update(w, plus, m, v, step, hyper) if torch.any(x != plus) else fb
            ib = ideal_update(w, x, m, v, step.item()+1, hyper)
            ic = ideal_update(w, x.double()+dx.double(), m, v, step.item()+1, hyper)
            efa = vector(fb, fc-fb)
            efa["combined_squares"] = dot(fc, fc)
            efa["base_dot_combined"] = dot(fb, fc)
            actual.append(efa)
            eia = vector(ib, ic-ib)
            eia["combined_squares"] = dot(ic, ic)
            eia["base_dot_combined"] = dot(ib, ic)
            ideal.append(eia)
            source["optimizer"] = {"saved_m": m[j].item(), "saved_v": v[j].item(),
                                   "saved_step": step.item(), "fp32_base_delta": fb[j].item(),
                                   "fp32_combined_delta": fc[j].item(), "fp64_base_delta": ib[j].item(),
                                   "fp64_combined_delta": ic[j].item()}
            dmax, ix = torch.max((fc-fb).abs(), dim=0)
            z = ix.item()
            if measure is None or dmax.item() > measure[0]:
                measure = (dmax.item(), {"offset": start+z, "base": x[z].item(), "relation": dx[z].item(),
                                         "combined_float32": plus[z].item(), "parameter": w[z].item(),
                                         "saved_m": m[z].item(), "saved_v": v[z].item(), "saved_step": step.item(),
                                         "fp32_base_delta": fb[z].item(), "fp32_combined_delta": fc[z].item(),
                                         "fp64_base_delta": ib[z].item(), "fp64_combined_delta": ic[z].item()})
        coordinates.append((xmax.item(), source))
    return {
        "name": name, "shape": list(param.shape), "parameter_count": param.numel(), "relation_autograd_unused": absent,
        "gradient": pieces(stats),
        "actual_adamw_base_vs_delta": pieces(actual) if actual else None,
        "ideal_adamw_base_vs_delta": pieces(ideal) if ideal else None,
        "max_relation_coordinate": max(coordinates, key=lambda pair: pair[0])[1],
        "max_fp32_step_difference_coordinate": measure[1] if measure else None,
        "decomposition": {
            "direct_combined_squares": math.fsum(x[0] for x in decomposition),
            "error_squares": math.fsum(x[1] for x in decomposition),
            "max_abs_error": max(x[2] for x in decomposition),
        } if decomposition else None,
    }


def grouped_stats(rows):
    result = {"parameters": sum(row["parameter_count"] for row in rows),
              "tensor_count": len(rows), "unused_relation_tensors": sum(row["relation_autograd_unused"] for row in rows)}
    for key in ("gradient", "actual_adamw_base_vs_delta", "ideal_adamw_base_vs_delta"):
        first = rows[0][key]
        if first is None:
            continue
        raw_names = tuple(k for k in first if k not in ("base_norm", "other_norm", "norm_ratio", "cosine"))
        summary = pieces([{k: row[key][k] for k in raw_names} for row in rows])
        if "combined_squares" in summary:
            combined = math.sqrt(summary["combined_squares"])
            den = summary["base_norm"] * combined
            summary.update({"combined_norm": combined, "base_combined_cosine": (
                max(-1.0, min(1.0, summary["base_dot_combined"]/den)) if den else None),
                "parameter_fraction_with_identical_base_and_combined_float32_delta":
                summary["other_exact_zero"]/result["parameters"] if key.startswith("actual") else None})
        result[key] = summary
    if rows[0]["decomposition"] is not None:
        items = [row["decomposition"] for row in rows]
        diff = math.sqrt(math.fsum(x["error_squares"] for x in items))
        expected = math.sqrt(math.fsum(x["direct_combined_squares"] for x in items))
        relative, maximum = diff/expected, max(x["max_abs_error"] for x in items)
        assert relative <= 2e-5 and maximum <= 2e-6
        result["decomposition"] = {"combined_norm": expected, "error_l2": diff,
                                   "relative_l2": relative, "max_abs_error": maximum}
    return result


def layer_of(name):
    if name.startswith("transformer.h."):
        return "block_" + name.split(".")[2]
    if name == "transformer.wte.weight":
        return "tied_token_embedding_lm_head"
    if name.startswith("transformer.wpe."):
        return "position_embedding"
    if name.startswith("transformer.ln_f."):
        return "final_layer_norm"
    raise ValueError(f"Unrecognized GPT2 parameter {name}")


def replay(model, teacher, windows, reg, saved, *, decomposition=False):
    started = perf_counter()
    named = tuple(model.named_parameters())
    assert len(named) == 76 and sum(p.numel() for _,p in named) == 30339456
    opts = optimizer_slots(saved, named) if saved else [None] * len(named)
    gradients, relation, scalars = compute(model, teacher, windows, reg)
    combined = compute(model, teacher, windows, reg, combined=True)[0] if decomposition else [None] * len(named)
    rows = [summarize_tensor(name, param, g, r, slot, c) for (name,param),g,r,slot,c in
            zip(named, gradients, relation, opts, combined)]
    layers = defaultdict(list)
    for row in rows:
        layers[layer_of(row["name"])].append(row)
    return {"losses": scalars, "whole_model": grouped_stats(rows),
            "layers": {layer: grouped_stats(items) for layer,items in layers.items()},
            "parameter_tensors": rows, "case_wall_seconds": perf_counter()-started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("teacher_model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    process.cpu_affinity([2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    stamp = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    print(f"GRAD-LM-01 replay PID {process.pid}", flush=True)
    reg, teacher, schedules, input_binding = setup(args.archive, args.ledger, args.teacher_model)
    common = {"pid": process.pid, "affinity": process.cpu_affinity(), "sources": input_binding,
              "source_commit": git("rev-parse", "HEAD").decode().strip(), "started_utc": stamp,
              "torch": torch.__version__, "python": sys.version, "available_memory_start": psutil.virtual_memory().available,
              "cpu_threads": [torch.get_num_threads(), torch.get_num_interop_threads()], "hyperparameters": ADAMW,
              "relation_coefficient": WEIGHT, "temperature": 2, "kd_beta": BETA}
    write(args.output / "setup.json", common)
    files = []
    for seed in SEEDS:
        tape, plan = schedules[seed]
        for family,_ in ARMS:
            saved, metadata = load_slot(args.archive, family, seed)
            identity = saved["identity"]
            assert identity["schedule_sha256"] == plan["schedule_sha256"]
            assert saved["step"] == len(tape) and saved["owned_tokens"] == plan["owned_tokens"]
            model = make_student(identity, seed, reg, saved)
            expected = metadata["final_model_tensor_sha256"]
            assert model_digest(model) == expected
            for batch_label, index in (("first", 0), ("terminal", saved["step"]-1)):
                key = f"{family}-{seed}-{batch_label}"
                print(f"begin {key} on saved endpoint", flush=True)
                results = replay(model, teacher, tape[index], reg, saved,
                                 decomposition=family == "ordinary_kd" and seed == SEEDS[0] and index == 0)
                assert model_digest(model) == expected
                path = args.output / f"{key}.json"
                write(path, {"input_binding": input_binding, "seed": seed, "state": "terminal_post_update",
                             "archived_arm": family, "saved_step": saved["step"],
                             "optimizer_updates_applied": saved["applied_updates"], "archived_scaler": saved["scaler"],
                             "fit_batch_one_based": index+1, "registered_windows": plan["scheduled_windows"][index],
                             "schedule_sha256": plan["schedule_sha256"], "checkpoint": metadata, **results})
                files.append(path)
                print(f"wrote {path} | {results['case_wall_seconds']:.2f}s", flush=True)
                if args.first_only:
                    return
            del saved, model
        a = read(slot_path(args.archive, "ordinary_kd", seed) / "setup.json")["identity"]
        b = read(slot_path(args.archive, "trig_r1", seed) / "setup.json")["identity"]
        assert a["initialization_sha256"] == b["initialization_sha256"] and a["architecture"] == b["architecture"]
        model = make_student(a, seed, reg, None)
        print(f"begin common initialization {seed}", flush=True)
        results = replay(model, teacher, tape[0], reg, None)
        assert model_digest(model) == a["initialization_sha256"]
        path = args.output / f"initialization-{seed}-first.json"
        write(path, {"input_binding": input_binding, "seed": seed, "state": "verified_common_initialization",
                     "initialization_sha256": a["initialization_sha256"], "fit_batch_one_based": 1,
                     "schedule_sha256": plan["schedule_sha256"], "registered_windows": plan["scheduled_windows"][0],
                     **results})
        files.append(path)
        print(f"wrote {path} | {results['case_wall_seconds']:.2f}s", flush=True)
        del model
    write(args.output / "manifest.json", {**common, "end_utc": datetime.now(timezone.utc).isoformat(),
                                          "wall_seconds": perf_counter()-begin, "cases": len(files),
                                          "artifacts": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                                                        for p in (*files, args.output/"setup.json")}})


if __name__ == "__main__":
    main()
