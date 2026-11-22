#!/usr/bin/env python3
"""Run authentic geometry screens and paired, train/dev-only MNIST ablations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qrkd.cli import git_info, read_json, sha256, write_json
from qrkd.feature_bank import TrajectoryBank
from qrkd.geometry import Geometry, diagnostics, fixed_draw, forward_taps, kd_loss, relation, variants
from qrkd.instrumentation_resources import peak_process_memory
from qrkd.training import freeze_teacher, model_digest
from qrkd.training_io import atomic_save, json_hash, load_vision, read_checkpoint
from qrkd.training_vision import vision_eval
from qrkd.vision_models import build_vision_model

DEVICE = torch.device("cpu")
BANK_SHA = "88b2a1496257a80b5ab4ad84343c6e687130f4fddfc030eed981ac2a1d341c11"
PROTOCOL = ROOT / "research/protocols/GEOM-001-G1.md"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def rng(seed, stream, epoch=0):
    serial = json.dumps(["BASE-002-D1", seed, stream, epoch], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(serial).digest()[:8], "big")


def data_and_ids(args):
    data = load_vision("mnist", args.vision_root)
    ledger = read_json(args.ledger)
    train = sorted(ledger["train"])
    dev = sorted(ledger["dev"])
    all_ids = set(train) | set(dev)
    if len(train) != 8192 or len(dev) != 2048 or len(all_ids) != len(train)+len(dev):
        raise ValueError("P1 train and development selection is incomplete or overlapping.")
    if not all(0 <= i < len(data.labels) for i in all_ids):
        raise ValueError("P1 train/dev selected IDs exceed official training rows.")
    return data, train, dev


def model_from(path, role):
    saved = read_checkpoint(path)
    if saved["role"] != role:
        raise ValueError(f"Expected a {role} checkpoint.")
    model = build_vision_model("mnist", role)
    model.load_state_dict(saved["state"] if role == "teacher" else saved["model"])
    expected = saved["fingerprint"] if role == "teacher" else saved["model_fingerprint"]
    if model_digest(model) != expected:
        raise ValueError("Model state does not match its frozen fingerprint.")
    if role == "teacher":
        freeze_teacher(model)
    return model.eval()


def median_defined(values):
    usable = [value for value in values if value is not None]
    return statistics.median(usable) if usable else None


def screen(args, config, data, train, dev):
    bank = TrajectoryBank(args.bank, expected_manifest_sha256=BANK_SHA)
    models = {step:model_from(args.train001 / f"student_{step:06d}.pt", "student") for step in (0, 4)}
    teacher = model_from(args.train001 / "teacher.pt", "teacher")
    frozen = model_digest(teacher)
    geometry = {k:v for k,v in variants(Geometry(**config["base"])).items() if v is not None}
    cap = config["screen"]["batch_size"]
    scopes = {"train":set(train), "dev":set(dev)}
    captures, records, cohort_receipts = [], [], []
    sources = {"bank":BANK_SHA, **{f"student_{step}":sha256(args.train001 / f"student_{step:06d}.pt") for step in models},
               "teacher":sha256(args.train001 / "teacher.pt")}
    for cohort, step, purpose, lanes in config["screen"]["bank_cells"]:
        cell = bank.load(cohort, step, purpose=purpose)
        eligible = set.union(*(scopes[lane] for lane in lanes))
        selected = [i for i, row in enumerate(cell.rows) if row["idx"] in eligible]
        keep = len(selected) - len(selected) % cap
        cohort_receipts.append({"cohort":cohort, "checkpoint":step, "purpose":purpose,
                                "eligible":len(selected), "kept":keep,
                                "tail_ids":[cell.rows[i]["idx"] for i in selected[keep:]]})
        if keep < cap:
            raise ValueError(f"Insufficient authorized rows for {cohort} checkpoint {step}.")
        for at in range(0, keep, cap):
            local = selected[at : at+cap]
            ids = [cell.rows[i]["idx"] for i in local]
            row_keys = [cell.rows[i]["key"] for i in local]
            images, y = data.batch(ids, DEVICE, torch.float32)
            if y.tolist() != [cell.rows[i]["label"] for i in local]:
                raise ValueError("Stored labels differ from authoritative training IDs.")
            with torch.no_grad():
                lt, t = forward_taps(teacher, images)
            ls, s = forward_taps(models[step], images)
            base, _, _ = kd_loss(ls, lt, y)
            diagnostic_targets = ("relu3", "down4")
            grads = torch.autograd.grad(base, tuple(s[key] for key in diagnostic_targets))
            grad_dict = dict(zip(diagnostic_targets, grads))
            t_error = float((t["relu3"] - torch.tensor(cell.teacher[local])).abs().max())
            s_error = float((s["relu3"].detach() - torch.tensor(cell.student[local])).abs().max())
            if max(t_error, s_error) > config["screen"]["tap_abs_tolerance"]:
                raise ValueError("Recomputed late tap differs from the accepted authentic bank.")
            fixed_seed = rng(config["screen"]["seed"], f"{cohort}:draw", at)
            draw, perm = fixed_draw(cap // config["base"]["group_size"], fixed_seed)
            values = {
                key:diagnostics(s[g.layer].double(), t[g.layer].double(), grad_dict[g.layer].double(), g, draw, perm)
                for key,g in geometry.items()
            }
            meta = {"cohort":cohort, "checkpoint":step, "batch":at//cap, "ids":ids, "keys":row_keys,
                    "p1_splits":["train" if i in scopes["train"] else "dev" for i in ids],
                    "draw":draw, "teacher_permutation":perm, "student_bank_error":s_error, "teacher_bank_error":t_error}
            captures.append({**meta, "student":{key:value.detach() for key,value in s.items()},
                             "teacher":t, "kd_task_gradients":grad_dict, "labels":y})
            records.append({**meta, "cells":values})
    if model_digest(teacher) != frozen or any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("Teacher moved during screen.")
    cutoff = config["screen"]["min_validation_gradient_norm"]
    validations = [row for row in records if row["cohort"] == "validation"]
    qualified = {}
    for key in geometry:
        values = [row["cells"][key]["relation_gradient_norm"] for row in validations]
        nz = sum(math.isfinite(value) and value > cutoff for value in values)
        cosines = [row["cells"][key]["gradient_cosine"] for row in validations]
        ratios = [row["cells"][key]["gradient_norm_ratio"] for row in validations]
        qualified[key] = {"qualifies":nz / len(values) >= config["screen"]["min_validation_liveness_fraction"],
                          "valid_cells":nz, "validation_cells":len(values),
                          "median_weighted_gradient_norm":statistics.median(values),
                          "median_gradient_cosine":median_defined(cosines),
                          "median_gradient_ratio":median_defined(ratios)}
    if not qualified["base"]["qualifies"]:
        raise ValueError("The registered base failed the bank liveness gate.")
    return {"sources":sources, "cohorts":cohort_receipts, "batch_records":records, "validation_summary":qualified,
            "candidates":{k:asdict(v) for k,v in geometry.items()}, "teacher_frozen":True}, captures


def schedule(train, seed, steps, batch_size, *, stream="batch-order"):
    generator = torch.Generator().manual_seed(rng(seed, stream, 0))
    perm = torch.randperm(len(train), generator=generator).tolist()
    if steps * batch_size > len(perm):
        raise ValueError("Registered mini-trajectory exceeds one seeded pass.")
    return [tuple(train[i] for i in perm[at : at+batch_size]) for at in range(0, steps*batch_size, batch_size)]


def warm_short_teacher(out, data, train, settings):
    torch.manual_seed(settings["teacher_seed"])
    teacher = build_vision_model("mnist", "teacher").train()
    optimizer = torch.optim.Adam(teacher.parameters(), lr=settings["lr"], foreach=False)
    initial = model_digest(teacher)
    batches = schedule(train, settings["teacher_order"], settings["teacher_steps"],
                       settings["batch_size"], stream="teacher-order")
    loss_fn = torch.nn.CrossEntropyLoss()
    losses = []
    for ids in batches:
        images, labels = data.batch(ids, DEVICE, torch.float32)
        loss = loss_fn(teacher(images), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    freeze_teacher(teacher)
    final = model_digest(teacher)
    if final == initial:
        raise ValueError("The short training teacher did not update.")
    path = out / "teacher.pt"
    atomic_save(path, {"role":"teacher", "state":teacher.state_dict(), "fingerprint":final,
                       "initial":initial, "batches":batches, "losses":losses})
    return teacher, path


def trajectories(args, config, data, train, dev, out):
    settings = config["short"]
    base = Geometry(**config["base"])
    result = read_json(args.screen / "screen.json")
    if result["candidates"]["base"] != asdict(base):
        raise ValueError("Screen and trajectory use different candidates.")
    chosen = {k:v for k,v in variants(base).items() if k == "kd_anchor" or result["validation_summary"][k]["qualifies"]}
    teacher, path = warm_short_teacher(out, data, train, settings)
    fingerprint = model_digest(teacher)
    records = []
    for seed in settings["seeds"]:
        batches = schedule(train, seed, settings["steps"], settings["batch_size"])
        group_count = settings["batch_size"] // base.group_size
        draws = [fixed_draw(group_count, rng(seed, "tuple-construction", index)) for index in range(settings["steps"])]
        control_hash = json_hash({"batches":batches,"draws":draws})
        for label, geometry in chosen.items():
            torch.manual_seed(rng(seed, "initialization"))
            model = build_vision_model("mnist", "student")
            initial = model_digest(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], foreach=False)
            cpu = time.process_time()
            stage = time.perf_counter()
            log = []
            model.train()
            for step, (ids, (draw, perm)) in enumerate(zip(batches, draws), 1):
                x, y = data.batch(ids, DEVICE, torch.float32)
                with torch.no_grad():
                    lt, t = forward_taps(teacher, x)
                ls, s = forward_taps(model, x)
                task, ce, kd = kd_loss(ls, lt, y)
                raw_value = None
                if geometry is not None:
                    raw, _, _, _ = relation(s[geometry.layer], t[geometry.layer], geometry, draw, perm)
                    task = task + geometry.loss_weight * raw
                    raw_value = float(raw.detach())
                if not bool(torch.isfinite(task)):
                    raise ValueError(f"Nonfinite objective in {label} step {step}")
                optimizer.zero_grad(set_to_none=True)
                task.backward()
                optimizer.step()
                log.append({"step":step,"ids":ids,"relation":raw_value,
                            "ce":float(ce.detach()),"kd":float(kd.detach()),"objective":float(task.detach())})
            validation = vision_eval(model, data, dev, 64, DEVICE)
            final = model_digest(model)
            name = f"{label}-{seed}"
            atomic_save(out / f"{name}.pt", {"state":model.state_dict(), "initial":initial,"fingerprint":final,
                                             "geometry":asdict(geometry) if geometry else None,"seed":seed})
            write_json(out / f"{name}.json", log)
            row = {"arm":label,"seed":seed,"initial_fingerprint":initial,"final_fingerprint":final,
                   "steps":len(log),"schedule_sha256":control_hash, "dev":validation,
                   "wall_seconds":time.perf_counter()-stage,"process_cpu_seconds":time.process_time()-cpu}
            records.append(row)
            print(f"pid={os.getpid()} geometry={label} seed={seed} steps={len(log)} dev_count={validation['examples']}", flush=True)
    if model_digest(teacher) != fingerprint or any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("Teacher moved during matched trajectories.")
    return {"teacher":str(path),"teacher_sha256":sha256(path),"screen_sha256":sha256(args.screen / "screen.json"),
            "records":records,"teacher_frozen":True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("screen", "short"), required=True)
    for name in ("config", "vision-root", "ledger", "train001", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    print(f"pid={os.getpid()} GEOM {args.mode} output={out}", flush=True)
    start, wall, cpu = now(), time.perf_counter(), time.process_time()
    config = read_json(args.config)
    write_json(out / "config.json", config)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    error = None
    try:
        data, train, dev = data_and_ids(args)
        write_json(out / "data.json", {**data.provenance, "p1_ledger_sha256":sha256(args.ledger),
                                       "train_ids_sha256":json_hash(train),"dev_ids_sha256":json_hash(dev),
                                       "train_count":len(train),"dev_count":len(dev)})
        if args.mode == "screen":
            evidence, captures = screen(args, config, data, train, dev)
            atomic_save(out / "authentic_taps_and_task_gradients.pt", captures)
            write_json(out / "screen.json", evidence)
        else:
            write_json(out / "short.json", trajectories(args, config, data, train, dev, out))
    except (Exception, KeyboardInterrupt) as failure:
        error = f"{type(failure).__name__}: {failure}"
        traceback.print_exc()
    write_json(out / "manifest.json", {
        "task_id":"GEOM-001","run_id":out.name,"code":git_info(ROOT),
        "phase":args.mode,"pid":os.getpid(),"start":start,"end":now(),"exit_code":int(error is not None),
        "error":error,"device":"cpu","torch":torch.__version__,"threads":1,"python":sys.version,
        "protocol_sha256":sha256(PROTOCOL),"config_sha256":sha256(args.config),
        "argv":[sys.executable,"-B","-X","utf8",*sys.argv],"wall_seconds":time.perf_counter()-wall,
        "cpu_seconds":time.process_time()-cpu,"peak_cpu_resident":peak_process_memory(),
        "files_sha256":{p.name:sha256(p) for p in out.iterdir() if p.is_file()},
    })
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
