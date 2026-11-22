"""Exercise language queue pause, exact resume, and the exclusive writer lock."""

from pathlib import Path
import argparse
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from qrkd.comparative_design import R1, resolve_trial
from qrkd.comparative_language import development_windows, schedule_for
from qrkd.comparative_language_jobs import LanguageJobs, run_language_job
from qrkd.comparative_vision import read_json
from qrkd.language_training import _run_lock
from qrkd.training import freeze_teacher


def fresh_model(seed, width):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=23, n_positions=16, n_layer=1, n_embd=width, n_head=4,
                     bos_token_id=0, eos_token_id=0, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
                     use_cache=False)
    cfg._attn_implementation = "sdpa"
    return GPT2LMHeadModel(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    registration = read_json(ROOT / "configs/experiments/base002_registration.json")
    execution = read_json(ROOT / "configs/experiments/base002_language_execution.json")
    plan = read_json(ROOT / registration["design_path"])
    language = registration["native_training"]["language"]
    language.update({"train_context": 8, "train_stride": 4, "development_stride": 4,
                     "owned_train_token_floor": 30, "head_tile_tokens": 3, "logical_rows": 2})
    tokens = {"fit-a": tuple(range(1, 16)), "fit-b": (12, 3, 5, 8, 16, 18, 19, 21, 4, 7, 11, 2, 6)}
    dev = {"dev-p": (3, 12, 4, 5, 7, 13, 16, 2, 9, 6, 21)}
    test_seed = plan["development_seeds"][0]
    trial = resolve_trial(plan["trial_policy"], "trial", "development", R1, 0, test_seed)
    schedule = {test_seed: schedule_for(tokens, registration, test_seed)}
    dev_windows, dev_keys = development_windows(dev, registration)
    teacher = fresh_model(421, 64)
    freeze_teacher(teacher)

    def make_jobs(folder):
        return LanguageJobs(teacher=teacher, make_student=lambda seed: fresh_model(seed, 32),
                            train_tokens=tokens, dev_windows=dev_windows, dev_keys=dev_keys,
                            schedules=schedule, identity={"kind": "synthetic workflow fixture"},
                            registration=registration, execution=execution, runtime={"device": "cpu"},
                            output=folder, pad=0)

    blocked = False
    with _run_lock(args.output):
        try:
            with _run_lock(args.output):
                raise AssertionError("Two simultaneous result writers were allowed")
        except OSError:
            blocked = True
    counter = 0

    def request_pause():
        nonlocal counter
        counter += 1
        return counter >= 2

    paired = make_jobs(args.output / "paused")
    pause = run_language_job(paired, trial, math.inf, request_pause)
    paused_job = paired.output / trial.phase / trial.id
    if not blocked or pause["status"] != "administrative_pause" or pause["step"] != 1:
        raise AssertionError(f"Pause or lock did not work: {pause}")
    if not (paused_job / "student.latest.pt").exists() or (paused_job / "receipt.json").exists():
        raise AssertionError("Administrative pause did not retain resumable nonterminal state")
    resumed = run_language_job(paired, trial, math.inf)
    full = run_language_job(make_jobs(args.output / "continuous"), trial, math.inf)
    if resumed["status"] != full["status"] or full["status"] != "complete":
        raise AssertionError(f"Unfinished lifecycle smoke: {resumed}, {full}")
    for key in ("final_model_tensor_sha256", "applied_updates", "owned_train_tokens", "development", "steps"):
        if resumed[key] != full[key]:
            raise AssertionError(f"Resume mismatch at {key}: {resumed[key]}, {full[key]}")
    print(json.dumps({"writer_lock_excludes_concurrent_writer": blocked, "paused_after_optimizer_updates": 1,
                      "matched_final_state_and_metrics": True, "completed_updates": full["steps"],
                      "retained_valid_development_tokens": full["development"]["valid_tokens"],
                      "model_sha256": full["final_model_tensor_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
