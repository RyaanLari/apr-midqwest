"""TRAIN-001 language fixtures. No public-model training or held-out data."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    import numpy as np
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
except ModuleNotFoundError:
    torch = None
else:
    from qrkd.language_training import (Cursor, TrainConfig, TrainDocuments, Window, collate, run_segment,
                                        seed_run, tiled_token_sums, train_step)

OUTPUT = None
MEASUREMENTS = {}
PRESET = ROOT / "workstreams/quantum_extensions/train_language/g1_diagnostic.json"
VOCAB = "blue red green sea sky cloud quiet warm cold rain wet land now".split()


def config(**kw):
    base = json.loads(PRESET.read_text())
    base.update(corpus="tiny-training-text-v1", seed=139, context=7, stride=3, epochs=3, batch_rows=2,
                microbatch_rows=1, tile_tokens=2, lr=0.0007, distance_weight=0.2, angle_weight=0.3,
                qrkd_weight=0.4, student_width=32, student_heads=4, positions=24, dropout=0.2)
    base.update(kw)
    return TrainConfig(**base)


def models(cfg):
    seed_run(cfg.seed)
    def model(width, layers):
        settings = GPT2Config(vocab_size=len(VOCAB), n_positions=cfg.positions, n_embd=width,
                              n_layer=layers, n_head=cfg.student_heads, use_cache=False,
                              resid_pdrop=cfg.dropout, attn_pdrop=cfg.dropout, embd_pdrop=cfg.dropout,
                              bos_token_id=0, eos_token_id=0)
        settings._attn_implementation = "sdpa"
        return GPT2LMHeadModel(settings)
    return model(64, 2).requires_grad_(False).eval(), model(cfg.student_width, cfg.student_layers)


def source(parent):
    content = {"z": "red green sea blue rain", "a": "red green sea blue rain",
               "b": "sky cloud quiet warm cold rain wet land now blue green sea sky cloud quiet warm cold rain",
               "c": "rain blue", "d": "cloud quiet", "e": "sky", "blank": "    "}
    path = parent / "train.jsonl"
    path.write_bytes(b"".join((json.dumps({"document_id": k, "source_group": k, "split": "train", "text": t})
                              + "\n").encode() for k, t in content.items()))
    return TrainDocuments(path, lambda text: [VOCAB.index(w) for w in text.split()])


def equal_nested(case, a, b):
    if isinstance(a, torch.Tensor):
        case.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        case.assertEqual(a.keys(), b.keys())
        for key in a:
            equal_nested(case, a[key], b[key])
    elif isinstance(a, (tuple, list)):
        case.assertEqual(len(a), len(b))
        for left, right in zip(a, b):
            equal_nested(case, left, right)
    else:
        case.assertEqual(a, b)


@unittest.skipIf(torch is None, "Requires optional campaign torch and transformers")
class LanguageTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_exact_coverage_and_cursor(self):
        cfg = config(epochs=2)
        with tempfile.TemporaryDirectory() as d:
            docs = source(Path(d))
            states, targets, identities = [Cursor()], [], []
            while states[-1].epoch < cfg.epochs:
                windows, nxt = docs.batch(states[-1], cfg)
                replay, same = docs.batch(Cursor(**vars(states[-1])), cfg)
                self.assertEqual((windows, nxt), (replay, same))
                for row in windows:
                    identities.append((row.epoch, row.document_id, row.start, row.end))
                    targets.extend((row.epoch, row.document_id, i) for i in range(row.first_target, row.end))
                states.append(nxt)
            expected = {(e, k, i) for e in range(2) for k, n in (("a",5),("b",18),("c",2),("d",2))
                        for i in range(1,n)}
            self.assertEqual(set(targets), expected)
            self.assertEqual(len(targets), len(expected))
            self.assertEqual(docs.removed, 2)
            MEASUREMENTS["coverage"] = {"owned_targets": len(targets), "distinct_targets": len(set(targets)),
                                       "windows": len(identities), "epochs": 2, "removed_documents": docs.removed}

    def test_selected_logits_match_dense_and_masked_perturbations(self):
        seed_run(19)
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = torch.nn.Linear(5, len(VOCAB), bias=False, dtype=torch.double)
        s, t = Head(), Head()
        windows = [Window("overlap", 0, 3, 6, (1, 2, 4, 0, 3, 7)),
                   Window("other_doc", 0, 0, 1, (4, 0, 6))]
        ids, _, mask = collate(windows, 0, torch.device("cpu"))
        self.assertEqual(mask.tolist(), [[False,False,True,True,True], [True,True,False,False,False]])
        hidden = torch.randn(2, 6, 5, dtype=torch.double, requires_grad=True)
        fixed = torch.randn_like(hidden, requires_grad=True)
        T = 2.0
        ce, kd = tiled_token_sums(s, t, hidden, fixed, ids, mask, tile=2, temperature=T, kd=True)
        # Independent labels and predictions by explicit document/absolute ownership.
        positions = [(0,2,0),(0,3,3),(0,4,7),(1,0,0),(1,1,6)]
        with torch.no_grad():
            teacher_logit = t.lm_head(fixed)
        student_logit = s.lm_head(hidden)
        ce_ref, kd_ref = 0, 0
        for b, j, y in positions:
            a, bvec = student_logit[b,j], teacher_logit[b,j]
            ce_ref += a.logsumexp(0) - a[y]
            tl, sl = (bvec/T).log_softmax(0), (a/T).log_softmax(0)
            kd_ref += T*T*(tl.exp()*(tl-sl)).sum()
        checks = [float((ce-ce_ref).detach().abs()), float((kd-kd_ref).detach().abs())]
        grads = torch.autograd.grad((ce+0.5*kd)/len(positions), (hidden,s.lm_head.weight,t.lm_head.weight,fixed),
                                    allow_unused=True)
        reference = torch.autograd.grad((ce_ref+0.5*kd_ref)/len(positions), (hidden,s.lm_head.weight))
        checks.extend(float((a-b).abs().max()) for a,b in zip(grads[:2], reference))
        self.assertIsNone(grads[2])
        self.assertIsNone(grads[3])
        valid = torch.zeros(2,6,dtype=torch.bool)
        valid[:,:-1] = mask
        self.assertEqual(float(grads[0][~valid].abs().max()), 0.0)
        modified_ids = ids.clone()
        modified_ids[:,1:][~mask] = -99
        for sign in (-1,1):
            changed = hidden.detach().clone()
            changed[~valid] += sign * 100
            altered_teacher = fixed.detach().clone()
            altered_teacher[~valid] -= sign * 77
            changed.requires_grad_()
            c,k = tiled_token_sums(s,t,changed,altered_teacher,modified_ids,mask,
                                   tile=3,temperature=T,kd=True)
            checks.extend([float((c-ce.detach()).detach().abs()),float((k-kd.detach()).detach().abs())])
            updated = torch.autograd.grad((c+0.5*k)/len(positions), (changed,s.lm_head.weight))
            checks.extend(float((a-b).abs().max()) for a,b in zip(updated,reference))
        self.assertLess(max(checks), 1e-12)
        MEASUREMENTS["mask_parity"] = {"positions": positions, "valid_targets": len(positions),
                                       "max_value_or_gradient_abs_error": max(checks),
                                       "max_masked_adjoint": 0.0, "ce_sum": float(ce.detach()), "kd_sum": float(kd.detach())}

    def test_segment_replay_and_stale_tail(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            docs = source(base)
            source_id = {"teacher": "tiny-2layer-seeded", "vocab": VOCAB, "fixture": docs.sha256}
            def invoke(path, stop, *, resume=False, local_cfg=cfg):
                t, s = models(local_cfg)
                old = {k: v.clone() for k,v in t.state_dict().items()}
                result = run_segment(t,s,docs,local_cfg,pad_id=0,source_identity=source_id,output=path,
                                     stop_step=stop,checkpoint_every=2,resume=resume)
                self.assertTrue(all(torch.equal(v, old[k]) for k,v in t.state_dict().items()))
                self.assertTrue(all(p.grad is None for p in t.parameters()))
                return result
            full, cut = base/"full", base/"cut"
            complete = invoke(full, 6)
            partial = invoke(cut, 2)
            with (cut/"steps.jsonl").open("ab") as f:
                f.write(b"simulated uncommitted crash tail\n")
            with self.assertRaisesRegex(ValueError, "identity"):
                invoke(cut, 6, resume=True, local_cfg=replace(cfg, lr=cfg.lr*2))
            self.assertIn(b"crash tail", (cut/"steps.jsonl").read_bytes())
            resumed = invoke(cut, 6, resume=True)
            a, b = [torch.load(p/"checkpoint.pt", map_location="cpu", weights_only=True) for p in (full,cut)]
            for key in ("student","optimizer","scaler","rng","cursor","totals","identity"):
                equal_nested(self, a[key], b[key])
            def events(folder):
                out = [json.loads(x) for x in (folder/"steps.jsonl").read_text(encoding="utf-8").splitlines()]
                for entry in out:
                    entry.pop("step_wall_s")
                return out
            self.assertEqual(events(full), events(cut))
            self.assertEqual(complete["valid_targets"], sum(e["valid_targets"] for e in events(full)))
            self.assertEqual(resumed["steps"], 6)
            self.assertEqual(resumed["applied_steps"], 6)
            MEASUREMENTS["resume"] = {"cut_after":2, "final_steps":6, "valid_targets":resumed["valid_targets"],
                                       "cursor_at_cut":partial["cursor"], "cursor_at_end":resumed["cursor"],
                                       "nll_sum":resumed["ce_sum"],"kd_sum":resumed["kd_sum"],
                                       "matched":["model","AdamW moments","step IDs","RNG","scaler","teacher invariant",
                                                  "totals","token/tuple metadata","crash-tail rollback"]}
            if OUTPUT is not None:
                for path in (cut/"steps.jsonl",cut/"checkpoint.pt",base/"train.jsonl"):
                    shutil.copyfile(path,OUTPUT/path.name)

    def test_each_objective_changes_the_update(self):
        names = ["ce_weight","kd_weight","distance_weight","angle_weight","qrkd_weight"]
        cfg = config(dropout=0, microbatch_rows=1)
        windows = [Window("a",0,0,1,(5,2,8,0,3,4,9)), Window("b",0,2,4,(1,5,7,0))]
        def update(active):
            local_cfg = replace(cfg, **{n: float(n in active) for n in names})
            t,s = models(local_cfg)
            opt = torch.optim.SGD(s.parameters(),lr=0.05)
            witness = s.transformer.h[-1].mlp.c_proj.weight
            old = witness.detach().clone()
            res = train_step(t,s,opt,torch.amp.GradScaler("cuda",enabled=False),windows,local_cfg,0)
            self.assertTrue(res["optimizer_applied"])
            return (witness.detach()-old).flatten().double(), res
        everything, full = update(names)
        data = {}
        for name in names:
            only, isolated = update([name])
            without, _ = update(set(names)-{name})
            # A plain SGD step is linear in its loss gradients at the common initialization.
            distance = float((everything-without).norm())
            err = float((everything-without-only).abs().max())
            self.assertGreater(distance, 1e-7, name)
            self.assertLess(err, 3e-7, name)
            data[name] = {"norm_full_minus_omitted":distance,"isolated_update_norm":float(only.norm()),
                          "max_sgd_additivity_error":err}
        self.assertEqual(full["semantic_plan"]["pairs"], [(0,1),(1,2),(0,1),(2,3)])
        self.assertEqual(len(full["semantic_plan"]["keys"]),4)
        MEASUREMENTS["objective_updates"] = data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    OUTPUT = args.output
    if OUTPUT is not None:
        OUTPUT.mkdir(parents=True, exist_ok=False)
    if torch is not None:
        torch.set_num_interop_threads(1)
        try:
            import psutil
            available = psutil.Process().cpu_affinity()
            if 3 in available:
                psutil.Process().cpu_affinity([3])
        except (ImportError, AttributeError):
            pass
    log = io.StringIO()
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LanguageTrainingTests)
    result = unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    print(log.getvalue(), flush=True)
    if OUTPUT is not None:
        import platform
        import subprocess
        metrics = {"tests_run":result.testsRun,"successful":result.wasSuccessful(),"skipped":len(result.skipped),
                   "wall_seconds": time.perf_counter()-start,"metrics":MEASUREMENTS,"python":sys.version,
                   "platform": platform.platform(), "torch": str(torch.__version__) if torch is not None else None,
                   "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   "dirty":subprocess.check_output(["git","status","--porcelain"],text=True).strip()}
        (OUTPUT/"tests.log").write_text(log.getvalue(), encoding="utf-8")
        (OUTPUT/"metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    sys.exit(0 if result.wasSuccessful() and not result.skipped else 1)
