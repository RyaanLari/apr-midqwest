"""Inspect the frozen queue or advance its first incomplete fit by one restartable segment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from recipe import P, ROOT, emit, immutable, sha
from journal import verify


def state(path):
    import torch
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def tensor_digest(student):
    h = hashlib.sha256()
    for name, value in sorted(student.items()):
        h.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode()+b"\x00")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def archive_tail(path, offset, attempt):
    if path.stat().st_size < offset:
        raise ValueError("Journal shorter than durable checkpoint")
    with path.open("rb") as stream:
        stream.seek(offset)
        tail = stream.read()
    if tail:
        (attempt / "uncommitted-journal.bin").write_bytes(tail)


def call(argv, attempt, label, env):
    start = time.perf_counter()
    with (attempt / (label+".stdout")).open("xb") as stdout, (attempt / (label+".stderr")).open("xb") as stderr:
        proc = subprocess.run(argv, stdout=stdout, stderr=stderr, env=env, cwd=ROOT, check=False)
    immutable(attempt / (label+".json"), {"argv": argv, "elapsed_s": time.perf_counter()-start,
                                         "exit": proc.returncode, "finished": datetime.now(timezone.utc).isoformat()})
    if proc.returncode:
        raise RuntimeError(f"{label} exited {proc.returncode}; see {attempt}")


def advance(canonical, output, manifest, job, device):
    folder = output / "fits" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / "attempts" / uuid.uuid4().hex
    attempt.mkdir(parents=True)
    spec = P["datasets"][job["corpus"]]
    config_file = output / "configs" / (job["id"]+".json")
    if sha(config_file) != job["configuration_sha256"]:
        raise ValueError("Materialized config differs")
    cfg = json.loads(config_file.read_bytes())
    argv = [sys.executable, "-s", "-B", "-X", "utf8", str(Path(__file__).with_name("worker.py")),
            "--config", str(config_file), "--model", str(canonical/P["teacher"]["relative_model"]),
            "--language", str(canonical/spec["source"]), "--output", str(folder),
            "--device", device, "--checkpoint-every", str(P["checkpoint_every"])]
    env = dict(os.environ, HF_HUB_OFFLINE="1", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cp, journal = folder / "checkpoint.pt", folder / "steps.jsonl"
    immutable(folder/"worker.json", {"child_sha256":sha(Path(__file__).with_name("worker.py")),
              "runner_sha256":sha(ROOT/"scripts/run_language_distillation.py"), "deterministic":True})
    immutable(attempt/"started.json", {"id":job["id"],"utc":datetime.now(timezone.utc).isoformat(),
              "had_checkpoint":cp.exists(),"had_journal":journal.exists(), "device":device})
    pending_save=cp.with_suffix(".next")
    if pending_save.exists():
        os.replace(pending_save,attempt/"interrupted-checkpoint.next")
    if not cp.exists():
        if journal.exists() and journal.stat().st_size:
            raise ValueError("Nonempty journal without durable checkpoint; retain for investigation")
        if journal.exists():
            os.replace(journal,attempt/"empty-initialization-journal.bin")
        call(argv+["--stop-step", "0"], attempt, "initialize", env)
    before = state(cp)
    if before["identity"]["config"] != cfg or before["identity"]["corpus_sha256"] != spec["train_sha256"]:
        raise ValueError("Unexpected checkpoint source or recipe")
    archive_tail(journal, before["log_offset"], attempt)
    if before["totals"]["steps"] == 0:
        digest = tensor_digest(before["student"])
        identity = {"seed": job["seed"], "corpus": job["corpus"], "initial_student_sha256": digest,
                    "teacher_sha256": P["teacher"]["weight_sha256"], "train_sha256": spec["train_sha256"],
                    "torch": before["identity"]["torch"], "device": before["identity"]["device"]}
        for key in ("torch","cuda"):
            value = before["rng"][key]
            identity[key+"_rng_sha256"] = hashlib.sha256(value.numpy().tobytes()).hexdigest() if value is not None else None
        immutable(output / "paired" / f'{job["corpus"]}-{job["seed"]}.json', identity)
        immutable(folder / "initial.json", identity)
    if not (folder/"initial.json").exists():
        raise ValueError("Missing initialization receipt")
    cursor0, steps0 = before["cursor"], before["totals"]["steps"]
    del before
    if cursor0["epoch"] < cfg["epochs"]:
        call(argv+["--resume", "--stop-step", str(steps0+P["logical_steps_per_segment"])],
             attempt, "advance", env)
    after = state(cp)
    totals = after["totals"]
    recap = {"id": job["id"], "before_step": steps0, "before_cursor": cursor0, "totals": totals,
             "after_cursor": after["cursor"], "log_offset": after["log_offset"],
             "initial_receipt_sha256": sha(folder/"initial.json"), "checkpoint_sha256": sha(cp),
             "config_sha256": job["configuration_sha256"], "queue_sha256": sha(output/"queue.json"),
             "source": after["identity"], "official_rows": 0}
    if after["cursor"]["epoch"] == cfg["epochs"]:
        if totals["valid_targets"] != cfg["epochs"]*spec["train_targets"]:
            raise ValueError("End cursor and registered target count disagree")
        plans = json.loads(Path(__file__).with_name("registered_plans.json").read_bytes())
        expected = next(p for p in plans[job["corpus"]] if p["seed"] == job["seed"])
        recap["realized_schedule"] = verify(journal, expected, after["cursor"])
        if recap["realized_schedule"]["applied_steps"] != totals["applied_steps"]:
            raise ValueError("Applied update mismatch")
        immutable(folder/"completed.json", {k:v for k,v in recap.items() if k not in {"before_step","before_cursor"}})
    immutable(attempt/"progress.json", recap)
    print(json.dumps(recap, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--advance", action="store_true", help="One segment; experiments role after signed launch gates only")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    a = parser.parse_args()
    out = a.output.resolve()
    manifest = emit(out)
    def next_job():
        for i, job in enumerate(manifest["jobs"]):
            completed = out / "fits" / job["id"] / "completed.json"
            if not completed.exists():
                return i, job
            receipt = json.loads(completed.read_bytes())
            if receipt["id"] != job["id"] or receipt["config_sha256"] != job["configuration_sha256"]:
                raise ValueError("Unexpected completion receipt")
        return len(manifest["jobs"]), None
    if not a.advance:
        i, pending = next_job()
        print(json.dumps({"completed": i, "pending": pending, "total": len(manifest["jobs"])}))
        return
    sys.path.insert(0, str(ROOT/"src"))
    from qrkd.language_training import _run_lock
    with _run_lock(out):
        _, pending = next_job()
        if pending:
            advance(a.canonical.resolve(), out, manifest, pending, a.device)


if __name__ == "__main__":
    main()
