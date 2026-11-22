"""Prepare or run preregistered BASE-002 WikiText-2 comparisons."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from qrkd import comparative_relations as relations
from qrkd.comparative_design import R1, digest, queue_record, resolve_trial, seed_for
from qrkd.comparative_language import ADAMW, CORPUS, development_windows, load_lane, schedule_for
from qrkd.comparative_language_train import _banks, _hidden, train_update
from qrkd.cli import sha256
from qrkd.comparative_language_jobs import LanguageJobs, run_language_queue
from qrkd.comparative_vision import bind_cpu, read_json, write_json
from qrkd.language_training import _run_lock, collate
from qrkd.training import freeze_teacher, model_digest
from run_language_distillation import verified_sources


def model_inputs(args, model_dir, language_root, registration):
    _, tokenizer, origin = verified_sources(model_dir, language_root, CORPUS)
    spec = registration["native_training"]["language"]
    cuda = args.device == "cuda"
    device = torch.device("cuda:0" if cuda else "cpu")
    model = GPT2LMHeadModel.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, torch_dtype=torch.float16 if cuda else torch.float32,
        attn_implementation="sdpa", trust_remote_code=False).to(device)
    freeze_teacher(model)
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    if model.config.vocab_size != vocab:
        raise ValueError("Pinned tokenizer and teacher model vocabulary differ")
    cfg = GPT2Config(vocab_size=vocab, n_positions=spec["positions"], n_layer=spec["student_layers"],
                     n_embd=spec["student_width"], n_head=spec["student_heads"], use_cache=False,
                     bos_token_id=model.config.bos_token_id, eos_token_id=model.config.eos_token_id,
                     resid_pdrop=spec["dropout"], embd_pdrop=spec["dropout"], attn_pdrop=spec["dropout"])
    cfg._attn_implementation = "sdpa"
    return model, tokenizer, origin, cfg, device


def initialized_student(study, seed, config, device):
    init_seed = seed_for(study, seed, "initialization")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        model = GPT2LMHeadModel(config)
    return model.to(device)


def calibrate(args, out, *, teacher, config, device, registration, design, batches, plan, origin, setup_wall, setup_cpu):
    location = out / "training-only-calibration.json"
    if location.exists():
        raise FileExistsError("Use a distinct directory to record another device calibration")
    trial = resolve_trial(design["trial_policy"], "calibration", "calibration", R1, 0,
                          design["development_seeds"][0])
    spec, definitions = registration["native_training"]["language"], registration["losses"]
    begin, begin_cpu = time.perf_counter(), time.process_time()
    student = initialized_student(registration["study_id"], trial.seed, config, device)
    optimizer = torch.optim.AdamW(student.parameters(), **ADAMW)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    pad = config.eos_token_id
    windows = batches[0]
    with torch.no_grad():
        ids, attention, _ = collate(windows[:1], pad, device)
        hs = _hidden(student, ids, attention)
        ht = _hidden(teacher, ids, attention)
        sb, _, keys = _banks(hs, ht, windows[0])
    pair_list = [(i, j) for i, j in ((0, 1), (1, 2), (0, 1), (2, 3)) if j < len(keys)]
    if not pair_list:
        raise ValueError("First registered calibration row has no representative relation pair")
    pairs = torch.tensor(pair_list, dtype=torch.long, device=device)
    backend = relations.backend_identity_check(sb.values, pairs, spec["n_qubits"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start, cpu_start = time.perf_counter(), time.process_time()
    values = train_update(teacher, student, optimizer, scaler, windows, pad, spec, definitions, trial, {})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    measured = time.perf_counter() - start
    receipt = {"trial": asdict(trial), "source": origin, "schedule_sha256": plan["schedule_sha256"],
               "first_update_windows": plan["scheduled_windows"][0], "registered_dose_updates": len(batches),
               "registered_dose_valid_tokens": plan["owned_tokens"], "actual_valid_tokens": values["valid_targets"],
               "windows": len(windows), "context_max": max(len(w.ids) for w in windows),
               "backend_identity": backend, "losses": values, "optimizer": ADAMW,
               "setup_wall_s": setup_wall, "setup_cpu_s": setup_cpu, "update_wall_s": measured, "update_cpu_s": time.process_time() - cpu_start,
               "update_owned_tokens_per_s": values["valid_targets"] / measured,
               "projected_per_trial_update_wall_s": measured * len(batches),
               "measured_active_wall_s": time.perf_counter() - begin,
               "measured_active_cpu_s": time.process_time() - begin_cpu,
               "peak_device_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "device": args.device, "development_scored": False}
    write_json(location, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--ledger-manifest-sha256", help="Required exact approved release hash for CUDA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("calibrate", "trial", "compute"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--calibration-dir", type=Path, help="Same-device training-only calibration")
    parser.add_argument("--max-new-jobs", type=int, help="Stop at a clean boundary after these additional trials")
    parser.add_argument("--wall-minutes", type=float, help="Administrative launch length, separate from P1 budgets")
    parser.add_argument("--stop-file", type=Path, help="Cooperative pause marker checked between completed units")
    args = parser.parse_args()
    if args.wall_minutes is not None and not 0 < args.wall_minutes < float("inf"):
        parser.error("--wall-minutes must be a finite positive number")
    if args.max_new_jobs is not None and args.max_new_jobs < 1:
        parser.error("--max-new-jobs must be positive")
    if args.device == "cuda" and not args.ledger_manifest_sha256:
        parser.error("CUDA requires --ledger-manifest-sha256 from the approved corpus release")
    if args.mode != "calibrate" and args.calibration_dir is None:
        parser.error("Scored development modes need the same-device --calibration-dir")
    args.output.mkdir(parents=True, exist_ok=True)
    with _run_lock(args.output):
        execute(args)


def execute(args):
    setup_start, setup_cpu = time.perf_counter(), time.process_time()
    deadline = setup_start + 60 * args.wall_minutes if args.wall_minutes else float("inf")

    def pause():
        return time.perf_counter() >= deadline or (args.stop_file is not None and args.stop_file.exists())
    registration = read_json(ROOT / "configs/experiments/base002_registration.json")
    execution = read_json(ROOT / "configs/experiments/base002_language_execution.json")
    design = read_json(ROOT / registration["design_path"])
    if args.ledger_manifest_sha256 is not None:
        released_sha = sha256(args.ledger_dir / "language-manifest.json")
        if released_sha != args.ledger_manifest_sha256:
            raise ValueError("Corpus grouping and split manifest differs from the pinned release")
    runtime = bind_cpu(execution["logical_cpu_by_device"][args.device])
    runtime.update({"python": sys.executable, "argv": sys.argv, "source_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    if args.device == "cuda":
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.9, device=0)
        runtime["gpu"] = torch.cuda.get_device_name(0)
        runtime["cuda_index"] = 0
    args.output.mkdir(parents=True, exist_ok=True)
    teacher, tokenizer, origin, config, device = model_inputs(args, args.model, args.language, registration)
    origin["verified_upstream_spec002_train_sha256"] = origin.pop("train_sha256")
    origin["verified_upstream_spec002_manifest_sha256"] = origin.pop("manifest_sha256")
    origin.update({"teacher_dtype": str(next(teacher.parameters()).dtype), "attention": teacher.config._attn_implementation})
    train, _, train_manifest = load_lane(args.ledger_dir, "train", tokenizer, vocab=config.vocab_size)
    schedules = {seed: schedule_for(train, registration, seed) for seed in design["development_seeds"]}
    queues = queue_record(design)
    audit = {**runtime, "registration_sha256": digest(registration), "execution_sha256": digest(execution),
             "source": origin, "train": train_manifest, "queue_sha256": queues["queues_sha256"],
             "paired_schedules": {str(seed): val[1] for seed, val in schedules.items()},
             "setup_wall_s": time.perf_counter() - setup_start, "setup_cpu_s": time.process_time() - setup_cpu}
    if args.mode == "calibrate":
        if (args.output / "training-only-calibration.json").exists():
            raise FileExistsError("Training-only calibration receipt already exists in the selected directory")
        write_json(args.output / "frozen-inputs.json", audit)
        write_json(args.output / "registered-queues.json", queues)
        batches, plan = schedules[design["development_seeds"][0]]
        result = calibrate(args, args.output, teacher=teacher, config=config, device=device, registration=registration,
                           design=design, batches=batches, plan=plan, origin=origin,
                           setup_wall=audit["setup_wall_s"], setup_cpu=audit["setup_cpu_s"])
        print({key: result[key] for key in ("actual_valid_tokens", "update_wall_s", "update_owned_tokens_per_s",
                                          "projected_per_trial_update_wall_s", "registered_dose_updates")}, flush=True)
        return

    path = args.calibration_dir / "training-only-calibration.json"
    calibration = read_json(path)
    cal_inputs = read_json(args.calibration_dir / "frozen-inputs.json")
    for key in ("logical_cpu", "torch", "registration_sha256", "execution_sha256", "source", "train", "queue_sha256",
                "paired_schedules", "gpu"):
        if audit.get(key) != cal_inputs.get(key):
            raise ValueError(f"Calibration differs in registered device, split or source: {key}")
    if (calibration["device"] != args.device or calibration["development_scored"]
            or not calibration["losses"]["optimizer_applied"]):
        raise ValueError("Calibration did not exercise an applied training-only update on this backend")
    calibration.setdefault("setup_cpu_s", cal_inputs["setup_cpu_s"])
    dev, dev_groups, dev_manifest = load_lane(args.ledger_dir, "dev", tokenizer, vocab=config.vocab_size)
    train_groups = {record["source_group"] for record in train_manifest["rows"]}
    if set(train) & set(dev) or train_groups & set(dev_groups.values()):
        raise ValueError("Fit and development release share a physical ID or registered group")
    windows, keys = development_windows(dev, registration)
    identity = {"registration_sha256": digest(registration), "execution_sha256": digest(execution),
                "device": args.device, "logical_cpu": runtime["logical_cpu"], "gpu": runtime.get("gpu"),
                "torch": runtime["torch"], "source": origin, "teacher_tensor_sha256": model_digest(teacher),
                "fit_payload_sha256": train_manifest["payload_sha256"],
                "development_payload_sha256": dev_manifest["payload_sha256"],
                "development_ownership_sha256": digest(keys), "calibration_sha256": sha256(path)}
    marker = args.output / "study-identity.json"
    if marker.exists() and read_json(marker) != identity:
        raise ValueError("Directory contains language outcomes from a different registered identity")
    if not marker.exists():
        write_json(marker, identity)
        write_json(args.output / "registered-queues.json", queues)
        write_json(args.output / "study-manifest.json", {
            **audit, "development": {**dev_manifest, "owned_tokens": len(keys), "windows": len(windows),
                                       "owned_offsets_sha256": digest(keys)}})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_cost = {"wall_s": time.perf_counter() - setup_start, "cpu_s": time.process_time() - setup_cpu,
                 "runtime": runtime}

    def make_student(seed):
        return initialized_student(registration["study_id"], seed, config, device)

    jobs = LanguageJobs(teacher, make_student, train, windows, keys, schedules, identity,
                        registration, execution, runtime, args.output, config.eos_token_id)
    recorded = run_language_queue(jobs, args.mode, design, calibration, load_cost, args.max_new_jobs, pause)
    print(f"Recorded {recorded} {args.mode} language jobs", flush=True)


if __name__ == "__main__":
    main()
