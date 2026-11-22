"""Bounded document-window training with the SPEC-001/002 semantics and the G1 tiled head."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import baselines, dense, features
from .language_eval import canonical_text


KERNELS = {
    "s01_fidelity_r1": dense.KernelSpec(4, 1, "fidelity"),
    "s02_fidelity_r2": dense.KernelSpec(4, 2, "fidelity"),
    "projected_first_wire_r1": dense.KernelSpec(4, 1, "first_wire_hs"),
}


@dataclass(frozen=True)
class TrainConfig:
    corpus: str
    seed: int
    epochs: int
    context: int
    stride: int
    batch_rows: int
    microbatch_rows: int
    tile_tokens: int
    shuffle_documents: bool
    temperature: float
    ce_weight: float
    kd_weight: float
    distance_weight: float
    angle_weight: float
    qrkd_weight: float
    kernel: str
    lr: float
    weight_decay: float
    student_width: int
    student_heads: int
    student_layers: int
    positions: int
    dropout: float

    def __post_init__(self):
        positive = (self.epochs, self.context, self.stride, self.batch_rows, self.microbatch_rows,
                    self.tile_tokens, self.student_width, self.student_heads, self.student_layers, self.positions)
        if any(type(i) is not int or i < 1 for i in positive):
            raise ValueError("Positive integer counts are required")
        if type(self.seed) is not int or not 0 <= self.seed < (1 << 32):
            raise ValueError("Seed must be an unsigned 32-bit integer")
        if type(self.shuffle_documents) is not bool or not isinstance(self.corpus, str) or not self.corpus:
            raise ValueError("Invalid corpus or document shuffling flag")
        if not self.stride < self.context <= self.positions or self.microbatch_rows > self.batch_rows:
            raise ValueError("Incompatible stride, context or microbatch")
        if self.student_width % self.student_heads or self.student_width % 32 or self.kernel not in KERNELS:
            raise ValueError("Unsupported student dimensions or quantum kernel")
        coeff = (self.ce_weight, self.kd_weight, self.distance_weight, self.angle_weight, self.qrkd_weight)
        numbers = (*coeff, self.lr, self.weight_decay, self.temperature, self.dropout)
        if not all(math.isfinite(v) for v in numbers) or min(coeff) < 0 or not any(coeff):
            raise ValueError("Require finite nonnegative coefficients with an active term")
        if self.lr <= 0 or self.weight_decay < 0 or self.temperature <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid optimizer, temperature or dropout setting")


@dataclass(frozen=True)
class Cursor:
    epoch: int = 0
    document: int = 0
    window: int = 0


@dataclass(frozen=True)
class Window:
    document_id: str
    epoch: int
    start: int
    first_target: int
    ids: tuple[int, ...]

    @property
    def end(self):
        return self.start + len(self.ids)

    @property
    def owned(self):
        return self.end - self.first_target


class TrainDocuments:
    """Index byte offsets and content hashes. Keep at most one encoded document in memory."""
    def __init__(self, path, encode):
        self.path = Path(path)
        self.encode = encode
        digest = hashlib.sha256()
        keep, ids = {}, set()
        with self.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                digest.update(line)
                row = json.loads(line)
                doc = row["document_id"]
                if row["split"] != "train" or not isinstance(doc, str) or not doc or doc in ids:
                    raise ValueError("Expected distinct training document IDs")
                ids.add(doc)
                text = canonical_text(row["text"])
                if text.strip():
                    key = hashlib.sha256(text.encode("utf-8")).digest()
                    if key not in keep or doc < keep[key][0]:
                        keep[key] = (doc, offset)
        self.offsets = dict(sorted(keep.values()))
        self.sha256 = digest.hexdigest()
        self.document_count = len(self.offsets)
        self.removed = len(ids) - self.document_count
        if not self.offsets:
            raise ValueError("No eligible training documents")
        self._tokens = lru_cache(maxsize=1)(self._encode)
        self._order = lru_cache(maxsize=1)(self._epoch_order)

    def _encode(self, doc):
        with self.path.open("rb") as source:
            source.seek(self.offsets[doc])
            row = json.loads(source.readline())
        if row["document_id"] != doc or row["split"] != "train":
            raise ValueError("Training source changed after indexing")
        return tuple(self.encode(canonical_text(row["text"])))

    def _epoch_order(self, seed, epoch, shuffle):
        order = list(self.offsets)
        if shuffle:
            random.Random(f"language-order-v1/{seed}/{epoch}").shuffle(order)
        return order

    def batch(self, cursor, cfg):
        rows = []
        epoch, doc_index, window = cursor.epoch, cursor.document, cursor.window
        while len(rows) < cfg.batch_rows and epoch < cfg.epochs:
            doc = self._order(cfg.seed, epoch, cfg.shuffle_documents)[doc_index]
            tokens = self._tokens(doc)
            first = 1 if window == 0 else cfg.context + (window-1)*cfg.stride
            end = min(len(tokens), cfg.context + window*cfg.stride)
            start = max(0, end-cfg.context)
            if first < end:
                rows.append(Window(doc, epoch, start, first, tokens[start:end]))
            if end == len(tokens):
                window = 0
                doc_index += 1
                if doc_index == self.document_count:
                    epoch += 1
                    doc_index = 0
            else:
                window += 1
        return rows, Cursor(epoch, doc_index, window)


def collate(windows, pad_id, device):
    length = max(len(w.ids) for w in windows)
    ids = torch.full((len(windows), length), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    scored = torch.zeros((len(windows), length-1), dtype=torch.bool, device=device)
    for row, w in enumerate(windows):
        size = len(w.ids)
        ids[row, :size] = torch.tensor(w.ids, dtype=torch.long, device=device)
        attention[row, :size] = True
        scored[row, w.first_target-w.start-1:size-1] = True
    return ids, attention, scored


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def tiled_token_sums(student, teacher, sh, th, labels, mask, *, tile, temperature, kd):
    """Return exact full-vocabulary CE and T² KL sums on already shifted, owned positions."""
    s = sh[:, :-1][mask]
    t = th[:, :-1][mask].detach() if kd else None
    target = labels[:, 1:][mask]

    def block(a, b, y):
        with _autocast(a.device):
            logits = student.lm_head(a)
            if kd:
                with torch.no_grad():
                    fixed = teacher.lm_head(b)
        logits = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        ce = baselines.task_cross_entropy(logits, y) * len(y)
        if not kd:
            return ce, ce.new_zeros(())
        fixed = fixed.to(logits.dtype)
        kl = baselines.output_kd(logits, fixed, temperature=temperature) * len(y)
        return ce, kl

    ce = sh.new_zeros((), dtype=torch.float64 if sh.dtype == torch.float64 else torch.float32)
    kl = ce.clone()
    for start in range(0, len(target), tile):
        sl = slice(start, start+tile)
        c, k = checkpoint(block, s[sl], t[sl] if kd else None, target[sl],
                          use_reentrant=False, preserve_rng_state=False)
        ce, kl = ce+c, kl+k
    return ce, kl


def _eligible_positions(w):
    lo = w.first_target - w.start - 1
    hi = len(w.ids) - 2
    count = hi - lo + 1
    if count < 4:
        return tuple(range(lo, hi+1))
    g1 = (1, len(w.ids)//3, 2*len(w.ids)//3, hi)
    if g1[0] >= lo and len(set(g1)) == 4:
        return g1
    return tuple(lo + j*(count-1)//3 for j in range(4))


def _semantic_terms(sh, th, window, cfg):
    pos = _eligible_positions(window)
    sample = f"{window.epoch}/{window.document_id}/{window.start}-{window.end}"
    keys = [features.TokenKey(sample, window.document_id, window.start+p, window.ids[p]) for p in pos]
    sb = features.token_features(sh[:1, pos].float(), [keys], layer="student.ln_f")
    tb = features.token_features(th[:1, pos].detach().float(), [keys], layer="teacher.ln_f")
    pairs = [(i, j) for i, j in ((0, 1), (1, 2), (0, 1), (2, 3)) if j < len(keys)]
    triples = [(i, j, k) for i, j, k in ((0, 1, 2), (1, 2, 3)) if k < len(keys)]
    matching = features.pair_features(tb, sb, features.indexed_pairs(sb.keys, pairs))
    # Resolve correspondence for BASE-001 triple terms as well as REF-001 pairs.
    lookup = {key: i for i, key in enumerate(tb.keys)}
    ordered_teacher = tb.values[[lookup[key] for key in sb.keys]].detach()
    tri = torch.tensor(triples, dtype=torch.long, device=sh.device).reshape(-1, 3)
    raw = {}
    if cfg.qrkd_weight and pairs:
        spec = KERNELS[cfg.kernel]
        ks = dense.pair_values(sb.values, matching.student_indices, spec).values
        kt = dense.pair_values(tb.values.detach(), matching.teacher_indices, spec).values
        raw["relation"] = baselines.relation_loss(ks, kt)
    if cfg.distance_weight and len(set(pairs)) >= 2:
        raw["rkd_distance"] = baselines.rkd_distance(sb.values, ordered_teacher, matching.student_indices)
    if cfg.angle_weight and triples:
        raw["rkd_angle"] = baselines.rkd_angle(sb.values, ordered_teacher, tri)
    return raw, {"keys": [asdict(k) for k in keys], "pairs": pairs, "triples": triples}


def train_step(teacher, student, optimizer, scaler, windows, cfg, pad_id):
    device = next(student.parameters()).device
    teacher.eval()
    if any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Freeze the teacher before language training")
    student.train()
    optimizer.zero_grad(set_to_none=True)
    targets = sum(w.owned for w in windows)
    weights = {"task": cfg.ce_weight, "output_kd": cfg.kd_weight, "rkd_distance": cfg.distance_weight,
               "rkd_angle": cfg.angle_weight, "relation": cfg.qrkd_weight}
    need_relation = any((cfg.distance_weight, cfg.angle_weight, cfg.qrkd_weight))
    totals = {"ce_sum": 0.0, "kd_sum": 0.0}
    raw_values = {}
    pair_log = None
    active = False
    for start in range(0, len(windows), cfg.microbatch_rows):
        group = windows[start:start+cfg.microbatch_rows]
        ids, attention, mask = collate(group, pad_id, device)
        with _autocast(device):
            sh = student.transformer(input_ids=ids, attention_mask=attention, use_cache=False,
                                     return_dict=True).last_hidden_state
            th = None
            if cfg.kd_weight or (start == 0 and need_relation):
                with torch.no_grad():
                    th = teacher.transformer(input_ids=ids, attention_mask=attention, use_cache=False,
                                             return_dict=True).last_hidden_state
        ce, kd = tiled_token_sums(student, teacher, sh, th, ids, mask, tile=cfg.tile_tokens,
                                  temperature=cfg.temperature, kd=bool(cfg.kd_weight))
        totals["ce_sum"] += float(ce.detach())
        totals["kd_sum"] += float(kd.detach())
        terms = {"task": ce/targets, "output_kd": kd/targets}
        if start == 0 and need_relation:
            relation, pair_log = _semantic_terms(sh, th, windows[0], cfg)
            raw_values = {name: float(value.detach()) for name, value in relation.items()}
            terms.update(relation)
        effective = {name: weights[name] for name in terms if weights[name]}
        if effective:
            loss = baselines.combine_losses(terms, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; previous checkpoint remains replayable")
            scaler.scale(loss).backward()
            active = True
    old_scale = scaler.get_scale()
    if active:
        scaler.step(optimizer)
        scaler.update()
    return {**totals, "valid_targets": targets, "relations": raw_values, "semantic_plan": pair_log,
            "optimizer_applied": active and scaler.get_scale() >= old_scale,
            "scale_before": old_scale, "scale_after": scaler.get_scale(),
            "windows": [[w.epoch, w.document_id, w.start, w.end, w.first_target] for w in windows]}


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng(device):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def _restore_rng(states, device):
    random.setstate(states["python"])
    algorithm, keys, pos, has_gauss, cached = states["numpy"]
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(states["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"], device)


@contextmanager
def _run_lock(folder):
    # The OS releases the lock if a worker exits abnormally. Keep its pathname stable.
    with (folder / ".segment.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _save(path, state):
    temp = path.with_suffix(".next")
    with temp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def run_segment(teacher, student, docs, cfg, *, pad_id, source_identity, output,
                stop_step, resume=False, checkpoint_every=100):
    """Train through an absolute logical step; checkpoints commit cursor, RNG, weights and log together."""
    if type(stop_step) is not int or stop_step < 0 or type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("Require an absolute nonnegative stop step and a positive checkpoint interval")
    device = next(student.parameters()).device
    if next(teacher.parameters()).device != device:
        raise ValueError("Teacher and student must be on the same device")
    if int(student.config.vocab_size) != int(teacher.config.vocab_size) or not 0 <= pad_id < student.config.vocab_size:
        raise ValueError("Teacher, student and pad index must use the same vocabulary")
    if (student.config.n_embd, student.config.n_layer, student.config.n_head) != (
            cfg.student_width, cfg.student_layers, cfg.student_heads):
        raise ValueError("Student architecture differs from the training contract")
    if cfg.context > min(student.config.n_positions, teacher.config.n_positions):
        raise ValueError("Context exceeds the teacher or student position capacity")
    teacher.requires_grad_(False).eval()
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=64)
    identity = {"format": 1, "config": asdict(cfg), "corpus_sha256": docs.sha256, "pad_id": pad_id,
                "sources": source_identity, "device": str(device), "torch": str(torch.__version__),
                "implementation": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (Path(__file__), Path(baselines.__file__), Path(dense.__file__),
                                    Path(features.__file__), Path(__file__).with_name("language_eval.py"))}}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cp, journal = output / "checkpoint.pt", output / "steps.jsonl"
    with _run_lock(output):
        cursor = Cursor()
        totals = {"steps": 0, "applied_steps": 0, "valid_targets": 0, "ce_sum": 0.0, "kd_sum": 0.0}
        offset = 0
        if resume:
            saved = torch.load(cp, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError("Resume identity differs in data, model, device, code or training configuration")
            student.load_state_dict(saved["student"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            _restore_rng(saved["rng"], device)
            cursor, totals, offset = Cursor(**saved["cursor"]), saved["totals"], saved["log_offset"]
            del saved
            if journal.stat().st_size < offset:
                raise ValueError("Checkpoint points beyond the retained step journal")
            if stop_step < totals["steps"]:
                raise ValueError("Requested stop step precedes the committed trajectory")
        elif cp.exists() or journal.exists():
            raise FileExistsError("Run directory already contains a trajectory; resume or choose a fresh output")
        with journal.open("r+b" if resume else "x+b") as events:
            events.seek(offset)
            if resume:
                events.truncate(offset)  # discard only uncommitted steps after the durable checkpoint

            def commit():
                events.flush()
                os.fsync(events.fileno())
                _save(cp, {"identity": identity, "cursor": asdict(cursor), "totals": totals,
                           "log_offset": events.tell(), "student": student.state_dict(),
                           "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                           "rng": _rng(device)})

            if not resume:
                commit()
            last_saved = totals["steps"]
            while totals["steps"] < stop_step and cursor.epoch < cfg.epochs:
                start = time.perf_counter()
                windows, next_cursor = docs.batch(cursor, cfg)
                if not windows:
                    if totals["valid_targets"] == 0:
                        raise ValueError("No trainable next-token targets across the configured corpus")
                    cursor = next_cursor
                    commit()
                    break
                result = train_step(teacher, student, optimizer, scaler, windows, cfg, pad_id)
                totals["steps"] += 1
                totals["applied_steps"] += int(result["optimizer_applied"])
                for key in ("valid_targets", "ce_sum", "kd_sum"):
                    totals[key] += result[key]
                entry = {"step": totals["steps"], "from": asdict(cursor), "next": asdict(next_cursor),
                         **result, "step_wall_s": time.perf_counter()-start}
                events.write((json.dumps(entry, allow_nan=False) + "\n").encode("utf-8"))
                cursor = next_cursor
                if totals["steps"] % checkpoint_every == 0:
                    commit()
                    last_saved = totals["steps"]
            if last_saved != totals["steps"]:
                commit()
    return {**totals, "cursor": asdict(cursor), "exhausted": cursor.epoch >= cfg.epochs,
            "mean_training_nll": totals["ce_sum"]/totals["valid_targets"] if totals["valid_targets"] else None,
            "checkpoint": str(cp), "source_identity": source_identity}
