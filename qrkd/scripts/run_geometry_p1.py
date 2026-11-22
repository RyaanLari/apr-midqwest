#!/usr/bin/env python3
"""Replay the winning BASE-002 MNIST slot and its registered C04 replacements."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import ModuleType

from run_geometry import ROOT, now, rng, screen

import torch

from qrkd.cli import git_info, read_json, sha256, write_json
from qrkd.geometry import Geometry, fixed_draw, relation, variants
from qrkd.instrumentation_resources import peak_process_memory
from qrkd.training import model_digest
from qrkd.training_io import atomic_save, read_checkpoint


BASE_COMMIT = "b46a14ca59488d0dfb6017f636fe8ac3f4666dfb"
PINS = {
    "src/qrkd/comparative_design.py": "55e1242316eea4e4b9d170517aa48ce2be898030bfe15aea52782c1668599004",
    "src/qrkd/comparative_relations.py": "908517ae692edc2aa1121ee6e1468a657219ef20c04b557e5c798224d1715c31",
    "src/qrkd/comparative_vision.py": "37cb25994febdf221b201bd453c8c28a7835fec68696c8270e5207705050a580",
    "src/qrkd/comparative_vision_train.py": "66d9ab7dec61dd0a0894932c3fa90ac1adad6c1fe6db7e5a74eb3f157f4bca66",
    "configs/experiments/base002_registration.json": "848c511cf41cc6a97d52072f83ae3c1046a2f190eda4f7f63997035d327cf759"
}
REGISTRATION = "configs/experiments/base002_registration.json"
PROTOCOL = ROOT / "research/protocols/GEOM-001-G2.md"


def frozen_bytes(path):
    payload = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:{path}"], cwd=ROOT, timeout=10)
    if hashlib.sha256(payload).hexdigest() != PINS[path]:
        raise ValueError(f"BASE source differs from the committed file digest: {path}")
    return payload


def base_modules():
    modules = []
    for path in PINS:
        if path == REGISTRATION:
            continue
        name = f"qrkd.{Path(path).stem}"
        source = frozen_bytes(path)
        module = ModuleType(name)
        module.__file__ = f"{BASE_COMMIT}:{path}"
        sys.modules[name] = module
        exec(compile(source, module.__file__, "exec"), module.__dict__)
        modules.append(module)
    return modules[0], modules[2], modules[3]


def select_baseline(design, registration, base, code, inputs, teacher_state_hash):
    candidates = []
    seed_set = design["development_seeds"]
    for index, _ in enumerate(design["trial_policy"]["relation_configs"]):
        rows = []
        for seed in seed_set:
            trial = code.resolve_trial(design["trial_policy"], "trial", "development", code.R1, index, seed)
            folder = base / trial.id
            receipt_path = folder / "receipt.json"
            if not receipt_path.exists():
                raise FileNotFoundError(f"Pending registered C01 trial: {trial.id}")
            report = read_json(receipt_path)
            if (report["trial"] != asdict(trial) or report["teacher_sha256"] != teacher_state_hash or
                    report["registration_sha256"] != code.digest(registration) or
                    report["input_ids_sha256"] != inputs.provenance["id_hashes"]):
                raise ValueError("C01 slot, teacher or sample identity mismatch.")
            complete = report["status"] == "complete" and report["steps"] == 128
            if complete and (report["development"]["examples"] != len(inputs.ids["dev"]) or
                             not math.isfinite(report["development"]["accuracy"])):
                raise ValueError("Invalid comparative development result.")
            rows.append({"trial":asdict(trial),"job_id":trial.id,"complete":complete,
                         "receipt":str(receipt_path),"receipt_sha256":sha256(receipt_path),
                         "development":report["development"],"end_model_sha256":report["end_model_sha256"],
                         "teacher_sha256":report["teacher_sha256"]})
        eligible = all(row["complete"] for row in rows)
        correct_sum = sum(row["development"]["correct"] for row in rows) if eligible else None
        candidates.append({"slot":index,"eligible":eligible,"rows":rows,"correct_sum":correct_sum})
    eligible = [row for row in candidates if row["eligible"]]
    if not eligible:
        raise ValueError("No eligible paired C01 slot under the frozen protocol.")
    chosen = min(eligible, key=lambda row:(-row["correct_sum"],row["slot"]))
    return {"selected_slot":chosen["slot"],"rows":chosen["rows"],"all_candidates":candidates,
            "rule":"maximize mean dev accuracy across two complete seeds, exact tie by smaller slot"}


def make_objective(train_code, student, teacher, x, y, ids, trial, registration, draw, geometry, permutation):
    if geometry is None:
        return train_code.vision_loss(student, teacher, x, y, ids, trial, registration, draw, {})
    retained = {}

    def observe(name):
        def save(_module, _inputs, value):
            retained[name] = value
        return save

    def override(s, t, example_ids, registered_draw, _trial):
        if tuple(example_ids) != tuple(ids):
            raise ValueError("The declared sample IDs changed inside the geometry override.")
        prefix = registered_draw.quantum
        order = prefix + tuple(pair for pair in product(range(len(x)//geometry.group_size), repeat=2) if pair not in prefix)
        if geometry.layer == "down4":
            s, t = retained["student"], retained["teacher"]
        return relation(s, t, geometry, order, permutation)[0]

    # Both native taps come from the exact same registered forward, with one detached teacher.
    with student.trunk.down4.register_forward_hook(observe("student")), teacher.trunk.down4.register_forward_hook(observe("teacher")):
        return train_code.vision_loss(student, teacher, x, y, ids, trial, registration, draw, {},
                                      relation_override=override)


def fit(args, config, out, registration, design, cdesign, cvision, ctrain, inputs, teacher, selection, evidence):
    chosen = selection["selected_slot"]
    shared_teacher_before = model_digest(teacher)
    rows = []
    for seed in design["development_seeds"]:
        trial_base = cdesign.resolve_trial(design["trial_policy"], "trial", "development", cdesign.R1, chosen, seed)
        base_geom = Geometry(**config["base"])
        all_geometry = variants(base_geom)
        candidates = {name:g for name,g in all_geometry.items()
                      if name == "kd_anchor" or evidence["validation_summary"][name]["qualifies"]}
        schedule, audit = ctrain.paired_schedule(inputs, registration, seed)
        write_json(out / f"schedule-{seed}.json", audit)
        original = selection["rows"][design["development_seeds"].index(seed)]
        saved = read_json(Path(original["receipt"]).parent / "setup.json")["setup"]
        if audit["hash"] != saved["schedule_sha256"]:
            raise ValueError("P1 schedules differ from source paired C01 run.")
        for name, geometry in candidates.items():
            student = cvision.initialized_student(registration["study_id"], seed)
            starting = model_digest(student)
            if starting != saved["initialization_sha256"]:
                raise ValueError("Paired student weight initialization differs from C01.")
            optimizer = torch.optim.Adam(student.parameters(), **cvision.ADAM)
            trial = trial_base
            if name == "kd_anchor":
                trial = replace(trial, family=cdesign.KD, relation_coefficient=0, scale=1)
            elif name != "base":
                trial = replace(trial, scale=geometry.input_scale, relation_coefficient=geometry.loss_weight)
            begin, cpu = time.perf_counter(), time.process_time()
            log = []
            parity = None
            for step, (_, ids, draw) in enumerate(schedule, 1):
                x, y = inputs.data.batch(ids, "cpu", torch.float32)
                student.train()
                _, permutation = fixed_draw(4, rng(seed, "negative-controls", step))
                native = name in ("base", "kd_anchor")
                loss, terms = make_objective(ctrain, student, teacher, x, y, ids, trial, registration, draw,
                                             None if native else geometry, permutation)
                if name == "base" and step == 1:
                    alternate, _ = make_objective(ctrain, student, teacher, x, y, ids, trial, registration, draw,
                                                  geometry, permutation)
                    normal_grad = torch.autograd.grad(loss, tuple(student.parameters()), retain_graph=True)
                    alternate_grad = torch.autograd.grad(alternate, tuple(student.parameters()))
                    parity = {"loss_abs_error":float((loss.detach()-alternate.detach()).abs()),
                              "parameter_max_abs_error":max(float((a-b).abs().max()) for a,b in zip(normal_grad, alternate_grad))}
                    if parity["loss_abs_error"] > 1e-7 or parity["parameter_max_abs_error"] > 1e-6:
                        raise ValueError(f"Geometry base and shared objective differ: {parity}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not bool(torch.isfinite(loss)) or any(not bool(torch.isfinite(p.grad).all())
                                                          for p in student.parameters() if p.grad is not None):
                    raise ValueError(f"Nonfinite full-dose result in {name}.")
                optimizer.step()
                log.append({"step":step, "objective":float(loss.detach()),
                            **{k:float(value.detach()) for k,value in terms.items()}})
            dev = ctrain.evaluate(student, inputs, registration["native_training"]["vision"]["student_batch"])
            final = model_digest(student)
            exact = None
            if name == "base":
                exact = dev == original["development"] and final == original["end_model_sha256"]
                if not exact:
                    raise ValueError("Winning base replay differs from the paired C01 result.")
            stem = f"{name}-{seed}"
            atomic_save(out / f"{stem}.pt", {"model":student.state_dict(), "optimizer":optimizer.state_dict(),
                                             "geometry":asdict(geometry) if geometry else None, "seed":seed,
                                             "fingerprint":final})
            write_json(out / f"{stem}.json", log)
            rows.append({"arm":name,"seed":seed,"dev":dev,"steps":len(log),
                         "schedule_sha256":audit["hash"],"initialization_sha256":starting,"student_sha256":final,
                         "exact_base_c01_replay":exact,"base_override_parity":parity,
                         "wall_seconds":time.perf_counter()-begin,"cpu_seconds":time.process_time()-cpu})
            write_json(out / "progress.json", rows)
            print(f"pid={os.getpid()} P1 geometry={name} seed={seed} steps={len(log)}", flush=True)
    if model_digest(teacher) != shared_teacher_before or any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("The shared teacher changed.")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config","vision-root","ledger","bank","train001","baseline","output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--logical-cpu", type=int, default=5)
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    start, wall, cpu, error = now(), time.perf_counter(), time.process_time(), None
    print(f"pid={os.getpid()} C04 P1 output={out}", flush=True)
    try:
        cdesign, cvision, ctrain = base_modules()
        runtime = cvision.bind_cpu(args.logical_cpu)
        config = read_json(args.config)
        registration = json.loads(frozen_bytes(REGISTRATION))
        design = read_json(ROOT / registration["design_path"])
        inputs = cvision.official_train_inputs(args.vision_root, args.ledger.parent)
        teacher_path = args.baseline / "teacher.pt"
        teacher_file_hash = sha256(teacher_path)
        teacher, teacher_receipt = cvision.load_prepared_teacher(teacher_path, inputs, registration)
        selection = select_baseline(design, registration, args.baseline / "trial", cdesign, inputs,
                                    teacher_receipt["model_sha256"])
        slot = design["trial_policy"]["relation_configs"][selection["selected_slot"]]
        config["base"].update(input_scale=slot["scale"], loss_weight=slot["lambda"])
        write_json(out / "resolved_selection.json", {**selection,"config":config,"teacher_receipt":teacher_receipt,
                                                     "teacher_path":str(teacher_path),"teacher_file_sha256":teacher_file_hash,
                                                     "teacher_state_sha256":teacher_receipt["model_sha256"],
                                                     "runtime":runtime,"source":inputs.provenance})
        evidence, captures = screen(args, config, inputs.data, inputs.ids["train"], inputs.ids["dev"])
        write_json(out / "rebased_bank_screen.json", evidence)
        atomic_save(out / "rebased_bank_taps.pt", captures)
        rows = fit(args, config, out, registration, design, cdesign, cvision, ctrain, inputs, teacher, selection, evidence)
        write_json(out / "metrics.json", {"geometry":config["base"],"records":rows})
    except (Exception, KeyboardInterrupt) as problem:
        error = f"{type(problem).__name__}: {problem}"
        traceback.print_exc()
    write_json(out / "manifest.json", {
        "task_id":"GEOM-001","attempt_id":"G2","run_id":out.name,"phase":"P1 matched fixed-dose development",
        "code":git_info(ROOT),"baseline_source_commit":BASE_COMMIT,"verified_baseline_file_sha256":PINS,
        "protocol_sha256":sha256(PROTOCOL),"config_sha256":sha256(args.config),
        "pid":os.getpid(),"started_at":start,"finished_at":now(),"exit_code":int(error is not None),"error":error,
        "wall_seconds":time.perf_counter()-wall,"cpu_seconds":time.process_time()-cpu,
        "peak_cpu_resident":peak_process_memory(),"argv":[sys.executable,"-B","-X","utf8",*sys.argv],
        "files_sha256":{p.name:sha256(p) for p in out.iterdir() if p.is_file()},
    })
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
