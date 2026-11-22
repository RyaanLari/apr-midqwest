"""Bounded local GPT-2 gradient and memory calibration on training data."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import dense, features
from qrkd.cli import git_info, read_json, sha256, write_json
from qrkd.instrumentation_resources import peak_process_memory
from qrkd.language_eval import canonical_text

SEED = 55603
BATCH = 4
LENGTH = 512
TINY_LENGTH = 24
TEMPERATURE = 2.0
RELATION_WEIGHT = 0.1
KD_WEIGHT = 0.5
MEMORY_FRACTION = 0.90
PAIRS = ((0, 1), (1, 2), (0, 1), (2, 3))
SPEC = dense.KernelSpec(n_qubits=4, repetitions=2, measurement="fidelity")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(path, record):
    with path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def check_data(root, model):
    acquisition = read_json(model.parent / "acquisition.json")
    for name, expected in acquisition["files"].items():
        path = model / name
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Public checkpoint input hash mismatch: {path}")
    manifest = read_json(root / "manifest.json")
    corpus = root / "prepared/wikitext2-train.jsonl"
    expected = manifest["corpora"]["wikitext2"]["prepared_splits"]["train"]["sha256"]
    if sha256(corpus) != expected:
        raise ValueError("Training split bytes differ from the retained inventory.")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids, records = [], []
    with corpus.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Only training documents are authorized in this probe.")
            tokens = tokenizer.encode(canonical_text(row["text"]), add_special_tokens=False).ids
            if len(tokens) >= LENGTH:
                ids.append(tokens[:LENGTH])
                records.append({"document_id": row["document_id"], "split": "train", "token_count_in_document": len(tokens)})
            if len(ids) == BATCH:
                break
    if len(ids) != BATCH:
        raise ValueError("The pinned train stream supplied fewer than four eligible documents.")
    return ids, {"model_id": acquisition["model_id"], "model_revision": acquisition["revision"],
                 "model_files": acquisition["files"], "checkpoint_acquisition_sha256": sha256(model.parent / "acquisition.json"),
                 "corpus": manifest["corpora"]["wikitext2"]["corpus_id"], "corpus_revision": manifest["corpora"]["wikitext2"]["revision"],
                 "corpus_files": {"prepared/wikitext2-train.jsonl": expected},
                 "documents": records, "input_token_ids": ids}


def hidden(model, ids):
    return model.transformer(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state


def registered_keys(tokens, document_id, length):
    offsets = (1, length//3, 2*length//3, length-2)
    return tuple(features.TokenKey(f"train-prefix-{length}", document_id, i, tokens[i]) for i in offsets)


def relation(s, t, keys):
    offsets = tuple(key.offset for key in keys)
    sb = features.token_features(s[:1, offsets].float(), [keys], layer="student.ln_f")
    tb = features.token_features(t[:1, offsets].float(), [keys], layer="teacher.ln_f")
    pairs = features.indexed_pairs(sb.keys, PAIRS)
    mapping = features.pair_features(tb, sb, pairs)
    ks = dense.pair_values(sb.values, mapping.student_indices, SPEC).values
    kt = dense.pair_values(tb.values.detach(), mapping.teacher_indices, SPEC).values
    assert ks.requires_grad and not kt.requires_grad
    return F.smooth_l1_loss(ks, kt), {"keys": offsets, "student_values": ks.detach().tolist(), "teacher_values": kt.tolist()}


def head_losses(student, teacher, sh, th, labels, *, kd_impl="torch_kl"):
    with torch.autocast("cuda", dtype=torch.float16):
        student_logits = student.lm_head(sh)
        with torch.no_grad():
            teacher_logits = teacher.lm_head(th)
    s = student_logits.float()
    t = teacher_logits.float()
    ce = F.cross_entropy(s, labels, reduction="sum")
    s_log = F.log_softmax(s / TEMPERATURE, dim=-1)
    t_log = F.log_softmax(t / TEMPERATURE, dim=-1)
    if kd_impl == "torch_kl":
        kd = F.kl_div(s_log, t_log, reduction="sum", log_target=True)
    else:
        kd = (t_log.exp() * (t_log - s_log)).sum()
    return ce, kd * TEMPERATURE**2


def checksum_delta(parameter, before):
    return float((parameter.detach().float() - before).norm())


def tiny(t, s, ids, keys):
    s.eval()
    labels = ids[:, 1:].flatten()
    witness = s.transformer.h[-1].mlp.c_proj.weight
    teacher_witness = t.transformer.h[-1].mlp.c_proj.weight
    before = witness.detach().clone()
    teacher_before = teacher_witness.detach().clone()
    with torch.no_grad():
        th = hidden(t, ids)
    with torch.autocast("cuda", dtype=torch.float16):
        sh = hidden(s, ids)
    rel, pairs = relation(sh, th, keys)
    ce, kd = head_losses(s, t, sh[:, :-1].reshape(-1, s.config.n_embd), th[:, :-1].reshape(-1, t.config.n_embd), labels)
    cr, kr = head_losses(s, t, sh[:, :-1].reshape(-1, s.config.n_embd), th[:, :-1].reshape(-1, t.config.n_embd), labels,
                         kd_impl="explicit")
    assert abs(float((kd - kr).detach())) / labels.numel() <= 2e-5
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.float16):
            reference = s(ids, labels=ids, use_cache=False).loss.float()
        assert abs(float(reference - ce.detach() / labels.numel())) <= 2e-3
    grads = {}
    for name, objective in (("relation", rel), ("ce", ce/labels.numel()), ("kd", kd/labels.numel())):
        grad, = torch.autograd.grad(objective, witness, retain_graph=True)
        assert torch.isfinite(grad).all() and float(grad.norm()) > 1e-9
        grads[name] = float(grad.norm())
    detached = rel.detach().requires_grad_(True)
    bad, = torch.autograd.grad(detached, witness, allow_unused=True)
    assert detached.requires_grad and bad is None
    grad, = torch.autograd.grad(rel, witness)
    opt = torch.optim.SGD([witness], lr=1e-3)
    witness.grad = grad
    opt.step()
    update = checksum_delta(witness, before)
    assert update > 0
    with torch.no_grad():
        witness.copy_(before)
    witness.grad = None
    frozen = torch.equal(teacher_witness, teacher_before) and all(p.grad is None and not p.requires_grad for p in t.parameters())
    assert frozen
    count = labels.numel()
    return {"valid_targets": count, "sequence_length": ids.size(1), "ce_sum": float(ce.detach()),
            "ce_mean": float(ce.detach())/count, "hf_reference_ce_mean": float(reference),
            "kd_mean": float(kd.detach())/count, "explicit_kd_mean": float(kr.detach())/count,
            "relation_loss": float(rel.detach()), "relation_diagnostics": pairs, "witness_grad_norms": grads,
            "detached_requires_grad": detached.requires_grad, "detached_student_gradient_absent": bad is None,
            "relation_only_sgd_update_norm": update, "restored_student_witness": torch.equal(witness, before),
            "teacher_frozen_witness": frozen}


def run_step(t, s, optimizer, scaler, ids, keys, *, chunk_size, micro_size):
    targets = ids[:, 1:].numel()
    optimizer.zero_grad(set_to_none=True)
    ce_value, kd_value, rel_value = 0.0, 0.0, 0.0
    for begin in range(0, ids.shape[0], micro_size):
        local = ids[begin:begin+micro_size]
        with torch.no_grad():
            th = hidden(t, local)
        with torch.autocast("cuda", dtype=torch.float16):
            sh = hidden(s, local)
        rel = relation(sh, th, keys)[0] if begin == 0 else 0
        sh = sh[:, :-1, :].reshape(-1, s.config.n_embd)
        th = th[:, :-1, :].reshape(-1, t.config.n_embd)
        labels = local[:, 1:].reshape(-1)
        if chunk_size is None:
            ce, kd = head_losses(s, t, sh, th, labels)
        else:
            def chunk(a, b, y):
                return head_losses(s, t, a, b, y)
            ce, kd = 0, 0
            for at in range(0, labels.numel(), chunk_size):
                edge = slice(at, at+chunk_size)
                left, right = checkpoint(chunk, sh[edge], th[edge], labels[edge], use_reentrant=False,
                                         preserve_rng_state=False)
                ce, kd = ce + left, kd + right
        loss = (ce + KD_WEIGHT * kd) / targets + RELATION_WEIGHT * rel
        scaler.scale(loss).backward()
        ce_value += float(ce.detach())
        kd_value += float(kd.detach())
        if begin == 0:
            rel_value = float(rel.detach())
    prior_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    new_scale = scaler.get_scale()
    return {"valid_targets": targets, "ce_sum": ce_value, "ce_mean": ce_value/targets,
            "kd_mean": kd_value/targets, "relation": rel_value, "gradient_scaler_before": prior_scale,
            "gradient_scaler_after": new_scale, "optimizer_applied": new_scale >= prior_scale}


def measure(t, s, optimizer, scaler, ids, keys, name, phase, out, *, chunk_size, micro_size):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    record = {"stage":name, "phase":phase, "started_at":utc(), "logical_batch":list(ids.shape),
              "micro_batch":micro_size, "projection_tile_tokens":chunk_size,
              "status":"succeeded", "gpu_free_bytes_before":torch.cuda.mem_get_info()[0]}
    print(f"pid={os.getpid()} stage={name} phase={phase}", flush=True)
    try:
        record.update(run_step(t, s, optimizer, scaler, ids, keys, chunk_size=chunk_size, micro_size=micro_size))
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        record.update(status="out_of_memory", error=str(exc))
    duration = time.perf_counter() - begin
    record.update(finished_at=utc(), wall_seconds=duration, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    if record["status"] == "succeeded":
        record["valid_tokens_per_second"] = record["valid_targets"] / duration
    append(out / "stages.jsonl", record)
    print(f"pid={os.getpid()} {name} {phase} {record['status']} {duration:.3f}s", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--language", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    started, wall, cpu = utc(), time.perf_counter(), time.process_time()
    write_json(out / "status.json", {"pid":os.getpid(), "started_at":started, "status":"running"})
    print(f"pid={os.getpid()} loading verified inputs, output={out}", flush=True)
    error, monitor, init = None, None, {}
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        binary = shutil.which("nvidia-smi")
        if binary:
            cmd = [binary, "--query-gpu=timestamp,utilization.gpu,memory.used,memory.free",
                   "--format=csv,noheader,nounits", "--loop-ms=500"]
            with (out / "gpu-samples.csv").open("wb") as dest:
                monitor = subprocess.Popen(cmd, stdout=dest, stderr=subprocess.STDOUT)
            init["gpu_monitor"] = {"command":cmd, "pid":monitor.pid,
                                   "columns":["timestamp", "utilization_percent", "memory_used_mib", "memory_free_mib"]}
        ids, inputs = check_data(args.language, args.model)
        write_json(out / "inputs.json", inputs)
        tiny_keys = registered_keys(ids[0], inputs["documents"][0]["document_id"], TINY_LENGTH)
        full_keys = registered_keys(ids[0], inputs["documents"][0]["document_id"], LENGTH)
        ids = torch.tensor(ids, device="cuda", dtype=torch.long)
        t0 = time.perf_counter()
        teacher = GPT2LMHeadModel.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.float16, attn_implementation="sdpa",
        ).requires_grad_(False).eval().to("cuda")
        config = GPT2Config(vocab_size=teacher.config.vocab_size, n_positions=1024, n_layer=6, n_embd=384,
                            n_head=6, use_cache=False, bos_token_id=50256, eos_token_id=50256)
        config._attn_implementation = "sdpa"
        student = GPT2LMHeadModel(config).to("cuda")
        initial_t_version = tuple(p._version for p in teacher.parameters())
        init.update(model_load_wall_seconds=time.perf_counter()-t0, teacher_num_params=teacher.num_parameters(),
                    student_num_params=student.num_parameters(), student_hf_config=config.to_dict(),
                    device=torch.cuda.get_device_name(), cuda_global_bytes=torch.cuda.get_device_properties(0).total_memory,
                    memory_fraction=MEMORY_FRACTION, teacher_dtype="float16", student_params_dtype="float32",
                    attn_implementation={"teacher":teacher.config._attn_implementation,
                                         "student":student.config._attn_implementation},
                    loss_dtype="float32", activation_autocast_dtype="float16")
        probe = tiny(teacher, student, ids[:1, :TINY_LENGTH], tiny_keys)
        write_json(out / "tiny.json", probe)
        print(f"pid={os.getpid()} passed isolated relation, detach, CE and KD", flush=True)
        student.train()
        initial_student = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
        stages = (("full_logits", None, 4), ("checkpointed_head", 128, 4), ("micro_accum_checkpointed_head", 128, 1))
        for name, chunk, micro in stages:
            torch.manual_seed(SEED + 1)
            optimizer = torch.optim.AdamW(student.parameters(), lr=5e-5, foreach=False)
            scaler = torch.amp.GradScaler("cuda", init_scale=64)
            cold = measure(teacher, student, optimizer, scaler, ids, full_keys, name, "cold", out,
                           chunk_size=chunk, micro_size=micro)
            if cold["status"] == "succeeded":
                steady = measure(teacher, student, optimizer, scaler, ids, full_keys, name, "steady", out,
                                 chunk_size=chunk, micro_size=micro)
                if steady["status"] == "succeeded" and steady["optimizer_applied"]:
                    init["selected_scenario"] = name
                    break
            optimizer.zero_grad(set_to_none=True)
            del optimizer, scaler
            gc.collect()
            torch.cuda.empty_cache()
            student.load_state_dict(initial_student)
        if "selected_scenario" not in init:
            raise RuntimeError("No registered B4x512 steady scenario completed with an applied update.")
        init["teacher_weights_unchanged_version"] = initial_t_version == tuple(p._version for p in teacher.parameters())
        init["teacher_all_params_frozen"] = all(p.grad is None and not p.requires_grad for p in teacher.parameters())
        assert init["teacher_weights_unchanged_version"] and init["teacher_all_params_frozen"]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
            init["gpu_monitor"]["exit_code"] = monitor.returncode
    write_json(out / "manifest.json", {
        "run_id":out.name, "task_id":"EVAL-001", "attempt_id":"G1-resource", "scope":"Train-only one-step diagnostic and resource preflight, no held-out data.",
        "run_status":"succeeded" if error is None else "failed", "exit_code":int(error is not None), "error":error,
        "command_argv":[sys.executable,"-B","-X","utf8",*sys.argv], "started_at":started, "finished_at":utc(),
        "pid":os.getpid(), "code":git_info(ROOT), "protocol_sha256":sha256(Path(__file__).with_name("protocol.json")),
        "source_sha256":{name:sha256(ROOT / name) for name in ("src/qrkd/dense.py", "src/qrkd/features.py")},
        "file_sha256":{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "status.json"},
        "wall_seconds":time.perf_counter()-wall, "process_cpu_seconds":time.process_time()-cpu,
        "peak_resident_memory":peak_process_memory(), "seed":SEED,
        "python":sys.version, "os":platform.platform(), "cuda_version":torch.version.cuda,
        "libraries":{name:version(name) for name in ("torch","transformers","safetensors","tokenizers")},
        "setup":init,
    })
    write_json(out / "status.json", {"pid":os.getpid(), "started_at":started, "finished_at":utc(),
                                    "status":"succeeded" if error is None else "failed"})
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
