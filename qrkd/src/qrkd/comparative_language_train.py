"""Exact-vocabulary paired WikiText-2 training and token-weighted development."""

from dataclasses import asdict
import math
import time

import torch

from . import baselines, comparative_relations as relations, features
from .comparative_design import RKD, digest
from .language_eval import NLLSummary, TokenLoss, summarize
from .language_training import _autocast, _eligible_positions, collate, tiled_token_sums


class AdministrativePause(Exception):
    """An external resource boundary, independent of method-group scientific censoring."""


def _banks(hs, ht, window):
    pos = _eligible_positions(window)
    sample = f"{window.epoch}/{window.document_id}/{window.start}-{window.end}"
    keys = [features.TokenKey(sample, window.document_id, window.start+p, window.ids[p]) for p in pos]
    sb = features.token_features(hs[:1, pos].float(), [keys], layer="student.ln_f")
    tb = features.token_features(ht[:1, pos].detach().float(), [keys], layer="teacher.ln_f")
    return sb, tb, keys


def _semantic_terms(hs, ht, window, trial, spec, definitions, calibration):
    sb, tb, keys = _banks(hs, ht, window)
    pairs = [(i, j) for i, j in ((0, 1), (1, 2), (0, 1), (2, 3)) if j < len(keys)]
    triples = [(i, j, k) for i, j, k in ((0, 1, 2), (1, 2, 3)) if k < len(keys)]
    matched = features.pair_features(tb, sb, features.indexed_pairs(sb.keys, pairs))
    values = {}
    if trial.family == RKD:
        lookup = {key: index for index, key in enumerate(tb.keys)}
        s = relations.prepare_rows(sb.values)
        t = relations.prepare_rows(tb.values[[lookup[key] for key in sb.keys]])
        if len(set(pairs)) >= 2:
            values["rkd_distance"] = baselines.rkd_distance(
                s, t, matched.student_indices, delta=definitions["huber_delta"])
        if triples:
            values["rkd_angle"] = baselines.rkd_angle(
                s, t, torch.tensor(triples, dtype=torch.long, device=hs.device),
                delta=definitions["huber_delta"])
    elif pairs:
        values["relation"] = relations.relation_term(sb.values, tb.values, matched.student_indices,
                                                     matched.teacher_indices, trial, calibration,
                                                     definitions, spec["n_qubits"])
    return values, {"keys": [asdict(k) for k in keys], "pairs": pairs, "triples": triples}


def _hidden(model, ids, attention):
    return model.transformer(input_ids=ids, attention_mask=attention, use_cache=False,
                             return_dict=True).last_hidden_state


def train_update(teacher, student, optimizer, scaler, windows, pad, spec, definitions, trial, calibration):
    device = next(student.parameters()).device
    student.train()
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Comparative language requires an evaluation-mode detached teacher")
    optimizer.zero_grad(set_to_none=True)
    targets = sum(w.owned for w in windows)
    weights = {"task": 1 - trial.beta, "output_kd": trial.beta, "relation": trial.relation_coefficient,
               "rkd_distance": definitions["rkd_distance_weight"], "rkd_angle": definitions["rkd_angle_weight"]}
    totals = {"task_ce_sum": 0.0, "kd_sum": 0.0}
    relation_receipt = None
    step_objective = 0.0
    needs_relation = trial.relation_coefficient or trial.family == RKD
    for start in range(0, len(windows), spec["microbatch_rows"]):
        group = windows[start:start + spec["microbatch_rows"]]
        ids, attention, mask = collate(group, pad, device)
        with _autocast(device):
            hs = _hidden(student, ids, attention)
            ht = None
            if trial.beta or (start == 0 and needs_relation):
                with torch.no_grad():
                    ht = _hidden(teacher, ids, attention)
        ce, kd = tiled_token_sums(student, teacher, hs, ht, ids, mask, tile=spec["head_tile_tokens"],
                                  temperature=trial.temperature, kd=bool(trial.beta))
        totals["task_ce_sum"] += ce.detach().item()
        totals["kd_sum"] += kd.detach().item()
        terms = {"task": ce / targets}
        if trial.beta:
            terms["output_kd"] = kd / targets
        if start == 0 and needs_relation:
            semantic, plan = _semantic_terms(hs, ht, windows[0], trial, spec, definitions, calibration)
            terms.update(semantic)
            relation_receipt = {**plan, "raw_losses": {key: val.detach().item() for key, val in semantic.items()}}
        loss = baselines.combine_losses(terms, {key: weights[key] for key in terms})
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite exact-vocabulary training objective")
        step_objective += loss.detach().item()
        scaler.scale(loss).backward()
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("Unexpected teacher gradient")
    if not scaler.is_enabled() and any(not torch.isfinite(p.grad).all() for p in student.parameters()
                                       if p.grad is not None):
        raise FloatingPointError("Nonfinite CPU student gradient")
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return {**totals, "objective": step_objective, "valid_targets": targets,
            "optimizer_applied": scaler.get_scale() >= old_scale, "scale_before": old_scale,
            "scale_after": scaler.get_scale(), "relation": relation_receipt}


@torch.no_grad()
def evaluate(student, windows, target_keys, pad, head_tile, stop=lambda: False, *, microbatch_rows=1):
    """Independent rows in each forward, the same causal shift, and SPEC exactly-once totals."""
    student.eval()
    device = next(student.parameters()).device
    seen = {}
    document_nll = {}

    def token_batches():
        for offset in range(0, len(windows), microbatch_rows):
            if stop():
                raise AdministrativePause("Pause at an independent development-microbatch boundary")
            batch = windows[offset:offset + microbatch_rows]
            ids, attention, mask = collate(batch, pad, device)
            hidden = _hidden(student, ids, attention)
            predictors = hidden[:, :-1][mask]
            owned = ids[:, 1:][mask]
            values = []
            for start in range(0, len(owned), head_tile):
                sl = slice(start, start + head_tile)
                logits = student.lm_head(predictors[sl]).double()
                values.extend((torch.logsumexp(logits, dim=-1)
                               - logits.gather(1, owned[sl].unsqueeze(1)).squeeze(1)).tolist())
            if len(values) != sum(w.owned for w in batch) or not all(math.isfinite(v) for v in values):
                raise ArithmeticError("Shifted model values do not equal the finite expected target count")
            cursor = 0
            for w in batch:
                position = seen.get(w.document_id, 1)
                if position != w.first_target:
                    raise ArithmeticError("Document target gap or overlap across windows")
                seen[w.document_id] = w.end
                rows = values[cursor:cursor+w.owned]
                cursor += w.owned
                document_nll.setdefault(w.document_id, []).append(math.fsum(rows))
                yield tuple(TokenLoss((w.document_id, p), value)
                            for p, value in zip(range(w.first_target, w.end), rows))
    score: NLLSummary = summarize(token_batches(), target_keys)
    docs = [{"id": key, "owned_targets": seen[key] - 1, "nll_sum": math.fsum(values)}
            for key, values in document_nll.items()]
    if sum(doc["owned_targets"] for doc in docs) != len(target_keys):
        raise ArithmeticError("Per-document and global target counts disagree")
    return {**asdict(score), "owned_key_sha256": digest(target_keys), "documents": docs,
            "attention_execution": "independent right-padded public causal rows", "nll_precision": "float64"}


@torch.no_grad()
def prepared_language_transform(teacher, student, train_tokens, pad, trial, registration):
    if not relations.needs_fit(trial.family):
        return {}, {}
    from .comparative_language import CORPUS, windows_for
    start, cpu = time.perf_counter(), time.process_time()
    spec, definitions = registration["native_training"]["language"], registration["losses"]
    fit = definitions["calibration_language"]
    device = next(student.parameters()).device
    order = list(train_tokens)[:fit["documents"]]
    windows = []
    for doc in order:
        windows.extend(windows_for(doc, train_tokens[doc], 0, spec["train_context"], spec["train_stride"]))
    windows = windows[:fit["windows_max"]]
    sb, tb, keys = [], [], []
    student.eval()
    for w in windows:
        ids, attention, _ = collate((w,), pad, device)
        ht = _hidden(teacher, ids, attention)
        hs = _hidden(student, ids, attention)
        s, t, rows = _banks(hs, ht, w)
        sb.append(s.values)
        tb.append(t.values)
        keys.extend(asdict(row) for row in rows)
    values = relations.calibrate(trial.family, torch.cat(sb), torch.cat(tb), definitions, corpus=CORPUS)
    return values, {"fit_document_ids": order, "fit_windows": len(windows), "rows": len(keys),
                    "fit_pairs_sha256": digest(keys), "gamma": values.get("gamma"), "parameters_added": 0,
                    "active_wall_s": time.perf_counter() - start, "active_cpu_s": time.process_time() - cpu}
