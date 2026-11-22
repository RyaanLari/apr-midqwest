"""Replay the six enrolled training windows and run the frozen PETE CPU comparison."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "workstreams/classical_baselines/language_local_observable")]
from run import data, FIELD, FIELD_HASH, FIELD_PATH
from probe import blob, ENROLL_COMMIT, OLD_DIR, file_hash
from geometry import EDGES, NATIVE, hidden_distances, midranks, spearman
from qrkd.comparative_design import digest
from qrkd.comparative_language import load_lane, schedule_for
from qrkd.comparative_language_train import _hidden
from qrkd.language_training import collate
from qrkd.training import model_digest
from run_comparative_language import initialized_student

PROTOCOL = ROOT / "research/protocols/W2-PETE-CPU.md"
DEFAULT_RESULT = ROOT / "research/evidence/language-wave/W2-PETE-CPU.json"
CPU = torch.device("cpu")
WEIGHTS = torch.tensor([.2, .3j, .5], dtype=torch.complex128)
POLYNOMIAL = torch.tensor([.1, .5, .25, .15], dtype=torch.float64)
METHODS = ("mixer", "row_l2_r1", "classical_pool")


def normalized(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def similarities(raw, method, circuit):
    bins = normalized(raw.reshape(4, 3, 32, -1).mean(dim=-1))
    i, j = torch.tensor(EDGES, dtype=torch.long).T
    if method == "row_l2_r1":
        wire = bins[:, -1].reshape(4, 8, 4).sum(dim=1)
        return ((wire[i] - wire[j]).mul(.5).cos().square()).prod(dim=-1)
    angles = bins[..., :16] + bins[..., 16:]
    if method == "classical_pool":
        states = normalized((angles * WEIGHTS[None, :, None]).sum(dim=1))
    elif method == "mixer":
        zero = circuit.zero_state((4,), 4, dtype=torch.complex128)
        mixed = circuit.polynomial_mix(zero, angles, WEIGHTS, POLYNOMIAL, 4, 1)
        states, _ = circuit.postselect(mixed)
    else:
        raise ValueError(method)
    return (states[i].conj() * states[j]).sum(dim=-1).abs().square()


def replay(artifacts, enrolled):
    model_dir = artifacts / "spec002-gpt2-checkpoint-20261122T050508Z/model"
    registration = json.loads((ROOT / "configs/experiments/base002_registration.json").read_bytes())
    for filename, key in [("model.safetensors", "teacher_weight_sha256_required"),
                          ("config.json", "teacher_config_sha256"), ("tokenizer.json", "tokenizer_file_sha256")]:
        assert file_hash(model_dir / filename) == enrolled[key]
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    corpus, _, release = load_lane(artifacts / "proto001-wikitext-articles-v2", "train", tokenizer, vocab=50257)
    schedule, tape = schedule_for(corpus, registration, 104729)
    assert tape["schedule_sha256"] == enrolled["fit_tape_sha256"]
    assert release["payload_sha256"] == enrolled["fit_file_sha256"]
    teacher = GPT2LMHeadModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True,
                torch_dtype=torch.float32, trust_remote_code=False, attn_implementation="sdpa")
    spec = registration["native_training"]["language"]
    cfg = GPT2Config(vocab_size=teacher.config.vocab_size, n_positions=spec["positions"],
                     n_layer=spec["student_layers"], n_embd=spec["student_width"], n_head=spec["student_heads"],
                     use_cache=False, bos_token_id=teacher.config.bos_token_id, eos_token_id=teacher.config.eos_token_id,
                     resid_pdrop=spec["dropout"], embd_pdrop=spec["dropout"], attn_pdrop=spec["dropout"])
    cfg._attn_implementation = "sdpa"
    student = initialized_student(registration["study_id"], 104729, cfg, CPU)
    assert model_digest(student) == enrolled["student_initialized_tensor_sha256_required"]
    for model in (student, teacher):
        model.requires_grad_(False).eval()
    contexts = {}
    for row in enrolled["batches"]:
        batch = row["actual_zero_based"]
        assert tape["scheduled_windows"][batch] == row["full_B4"]
        windows = schedule[batch]
        ids, attention, owned = collate(windows, teacher.config.eos_token_id, CPU)
        assert digest(dict(ids=ids.tolist(), attention=attention.tolist(), owned=owned.tolist())) == row["ids_attention_owned_sha256"]
        ids, attention, owned = collate(windows[:1], teacher.config.eos_token_id, CPU)
        positions = torch.tensor(row["positions_row0"])
        triples = positions[:, None] + torch.tensor([-2, -1, 0])
        assert positions.tolist() == [63, 84, 105, 126] and attention[0, triples].all() and owned[0, positions].all()
        for pos, key in zip(positions.tolist(), row["keys"], strict=True):
            assert (key["document_id"], key["offset"], key["token_id"]) == (
                windows[0].document_id, windows[0].start + pos, ids[0, pos].item())
        with torch.no_grad():
            for role, model in [("teacher", teacher), ("student", student)]:
                contexts[f"{role}_{batch:03d}"] = _hidden(model, ids, attention)[0, triples].numpy()
    return contexts


def gradient_record(method, student, teacher, circuit, batch):
    # Edges 01,12,01,23 in the lexicographic list of unique pairs.
    native = [EDGES.index(edge) for edge in NATIVE]
    s = student.detach().requires_grad_()
    t = teacher.detach().requires_grad_()
    target = similarities(t, method, circuit).detach()[native]

    def loss(features):
        return .025 * F.huber_loss(similarities(features, method, circuit)[native], target, delta=1.)

    value = loss(s)
    g, gt = torch.autograd.grad(value, (s, t), allow_unused=True)
    norms = g.norm(dim=(0, 2))
    out = dict(loss=value.item(), student_norm=g.norm().item(), norms_oldest_to_latest=norms.tolist(),
               teacher_detached=gt is None and not target.requires_grad)
    passed = bool(torch.isfinite(g).all() and g.norm() > 0 and out["teacher_detached"])
    if method == "mixer":
        rng = torch.Generator().manual_seed(104729 + batch)
        direction = torch.randn(s.shape, generator=rng, dtype=s.dtype)
        direction /= direction.norm()
        with torch.no_grad():
            fd = ((loss(s + 1e-5 * direction) - loss(s - 1e-5 * direction)) / 2e-5).item()
        ad = (g * direction).sum().item()
        out.update(finite_difference=fd, autograd_directional=ad, absolute_error=abs(fd - ad))
        passed &= abs(fd - ad) <= 1e-10 + 3e-5 * abs(ad)
    out["passed"] = passed
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pete", type=Path, default=ROOT.parent / "PETE")
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--raw", type=Path, default=ROOT / "artifacts/W2-PETE-CPU-v1/contexts.npz")
    p.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    args = p.parse_args()
    if args.raw.exists() or args.result.exists():
        raise FileExistsError("Use fresh --raw and --result paths for a replay")
    start = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = args.pete / "midqwest/circuits.py"
    assert hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == "dfa2ee540468a6acfa5ca43fd3b1ad0079a963769ad4a9939b08b5abead64d13"
    loader = importlib.util.spec_from_file_location("pete_circuit", source)
    circuit = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(circuit)
    enrolled = json.loads(blob(ROOT, ENROLL_COMMIT, OLD_DIR + "/enrollment.json"))
    anchors, cache = data()
    expected = json.loads(blob(ROOT, FIELD, FIELD_PATH))["rank_statistics"]["all_unique_edges"]["correlations"]
    contexts = replay(args.artifacts, enrolled)
    rows = []
    for (batch, signed_s, signed_t, identity, js, prior_rho), ref in zip(anchors, expected, strict=True):
        check = {}
        for role, signed in [("teacher", signed_t), ("student", signed_s)]:
            endpoint = torch.from_numpy(contexts[f"{role}_{batch:03d}"])[:, -1]
            check[role] = (endpoint-signed).abs().max().item() / max(1., signed.abs().max().item())
            assert check[role] <= 1e-4, (batch, role, check[role])
        t, s = [torch.from_numpy(contexts[f"{role}_{batch:03d}"]).double() for role in ("teacher", "student")]
        distances = {m: (1 - similarities(t, m, circuit)).tolist() for m in METHODS}
        distances["native_r1"] = hidden_distances(t[:, -1].numpy())[0]["native_r1"].tolist()
        ranks = {m: spearman(midranks(values), midranks(js)) for m, values in distances.items()}
        assert ref["batch_index"] == batch and abs(ranks["row_l2_r1"] - prior_rho) < 1e-12
        assert abs(ranks["native_r1"] - ref["rank_spearman"]["native_r1"]) < 1e-12
        gradients = {m: gradient_record(m, s, t, circuit, batch) for m in METHODS}
        rows.append(dict(batch=batch, identity=identity, endpoint_scaled_max_error=check, js_nats=js,
                         teacher_distances=distances, ranks=ranks, gradients=gradients))
    means = {m: (float(np.mean([r["ranks"][m] for r in rows])) if all(r["ranks"][m] is not None for r in rows)
                 else None) for m in rows[0]["ranks"]}
    comparisons = {}
    for control in METHODS[1:]:
        defined = means["mixer"] is not None and means[control] is not None
        wins = sum(r["ranks"]["mixer"] > r["ranks"][control] + 1e-12 for r in rows) if defined else None
        gain = means["mixer"] - means[control] if defined else None
        comparisons[control] = dict(mean_gain=gain, strict_wins=wins, passed=defined and wins >= 4 and gain >= .05)
    args.raw.parent.mkdir(parents=True, exist_ok=True)
    with args.raw.open("xb") as f:
        np.savez_compressed(f, **contexts)
    result = dict(protocol_commit="000d327", protocol_sha256=file_hash(PROTOCOL), script_sha256=file_hash(Path(__file__)),
                  git_head=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                  git_status=subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"], text=True),
                  started_utc=start_utc, elapsed_seconds=time.perf_counter()-start, pid=os.getpid(), host=platform.node(),
                  torch=torch.__version__, numpy=np.__version__, transformers=transformers.__version__, python=platform.python_version(),
                  torch_threads=1, device="cpu", optimizer_updates=0, gpu_seconds=0, seed=104729, pete_source_sha256=file_hash(source),
                  field_commit=FIELD, field_sha256=FIELD_HASH, cache=cache, enrollment_commit=ENROLL_COMMIT,
                  student_initialization_sha256=enrolled["student_initialized_tensor_sha256_required"],
                  context_archive=args.raw.name, context_sha256=file_hash(args.raw), rows=rows,
                  mean_rho=means, comparisons=comparisons,
                  gpu_recommended=all(c["passed"] for c in comparisons.values()) and
                                  all(g["passed"] for r in rows for g in r["gradients"].values()))
    with args.result.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: result[k] for k in ("mean_rho", "comparisons", "gpu_recommended", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
