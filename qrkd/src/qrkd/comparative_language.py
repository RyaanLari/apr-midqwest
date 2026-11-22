"""Pinned WikiText-2 development inputs, per-window ownership and paired schedule."""

from collections import Counter
import json

from .cli import sha256
from .comparative_design import digest, epoch_order, seed_for
from .comparative_vision import read_json
from .language_eval import _windows, canonical_text
from .language_training import Window


CORPUS = "wikitext2"
ADAMW = {"lr": 0.00005, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8}


def load_lane(ledger_dir, lane, tokenizer, *, vocab):
    if lane not in ("train", "dev"):
        raise ValueError("Only comparative fit and development are released")
    release_path = ledger_dir / "language-manifest.json"
    release = read_json(release_path)["namespaces"][CORPUS]
    selected = ledger_dir / f"{CORPUS}.selected.json"
    payload = ledger_dir / f"{CORPUS}.{lane}.jsonl"
    for path in (selected, payload):
        if sha256(path) != release["files"][path.name]:
            raise ValueError(f"Bad comparative release hash for {path.name}")
    representatives = read_json(selected)[lane]
    expected = release["selected"][lane]
    if not 0 < expected["unique_groups"] <= (256 if lane == "train" else 32):
        raise ValueError("Selected unique source groups exceed the registered lane limit")
    groups = {}
    tokens = {}
    with payload.open("rb") as source:
        for line in source:
            row = json.loads(line)
            key = row["document_id"]
            if row["split"] != ("train" if lane == "train" else "validation") or key in tokens:
                raise ValueError("Duplicate or wrong-partition physical document")
            groups[key] = row["source_group"]
            ids = tuple(tokenizer.encode(canonical_text(row["text"]), add_special_tokens=False).ids)
            if any(not 0 <= token < vocab for token in ids):
                raise ValueError("Input IDs exceed the bound public GPT-2 vocabulary")
            tokens[key] = ids
    if (list(tokens) != representatives or len(tokens) != expected["physical_rows"]
            or len(set(groups.values())) != expected["unique_groups"]):
        raise ValueError("Current document/token roster does not exactly match released IDs and groups")
    manifest = {"release_sha256": sha256(release_path), "selected_sha256": release["files"][selected.name],
                "payload": str(payload), "payload_sha256": release["files"][payload.name],
                "lane": lane, "counts": expected, "ids_sha256": digest(list(tokens)),
                "rows": [{"document_id": key, "source_group": groups[key], "tokens": len(ids),
                          "tokens_sha256": digest(ids)} for key, ids in tokens.items()]}
    return tokens, groups, manifest


def windows_for(document, tokens, epoch, context, stride):
    for start, end, first in _windows(tokens, context, stride):
        yield Window(document, epoch, start, first, tokens[start:end])


def schedule_for(tokens, registration, seed):
    spec = registration["native_training"]["language"]
    study = registration["study_id"]
    reach = spec["owned_train_token_floor"]
    rows_per_update = spec["logical_rows"]
    if not any(len(tokens[doc]) > 1 for doc in tokens):
        raise ValueError("No next-token target in the released training lane")
    seeds = {stream: seed_for(study, seed, stream) for stream in
             ("initialization", "batch-order", "tuple-construction", "dropout", "negative-controls")}
    epoch, owned, pending = 0, 0, []
    batches = []
    while owned < reach:
        order = epoch_order(tokens, study, seed, "batch-order", epoch)
        for document in order:
            pending.extend(windows_for(document, tokens[document], epoch,
                                       spec["train_context"], spec["train_stride"]))
            while len(pending) >= rows_per_update and owned < reach:
                group, pending = pending[:rows_per_update], pending[rows_per_update:]
                owned += sum(window.owned for window in group)
                batches.append(tuple(group))
            if owned >= reach:
                break
        epoch += 1
    manifest = []
    for group in batches:
        manifest.append([{"epoch": w.epoch, "document_id": w.document_id, "start": w.start,
                          "end": w.end, "first_owned": w.first_target,
                          "input_token_ids_sha256": digest(w.ids)} for w in group])
    counts = Counter(w.document_id for group in batches for w in group)
    return batches, {"schedule_sha256": digest(manifest), "seeds_epoch_zero": seeds,
                     "logical_updates": len(batches), "owned_tokens": owned, "scheduled_windows": manifest,
                     "physical_fit_documents": len(tokens), "visited_physical_documents": len(counts)}


def development_windows(tokens, registration):
    spec = registration["native_training"]["language"]
    result, expected = [], []
    for document, ids in tokens.items():
        result.extend(windows_for(document, ids, 0, spec["train_context"], spec["development_stride"]))
        expected.extend((document, pos) for pos in range(1, len(ids)))
    observed = [(w.document_id, loc) for w in result for loc in range(w.first_target, w.end)]
    if observed != expected or len(set(expected)) != len(expected) or not expected:
        raise ValueError("Development windows do not cover exact next-token owners")
    return result, expected
