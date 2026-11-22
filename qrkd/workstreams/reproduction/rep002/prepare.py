"""Check all authorized train/dev rows; emit content-free alias maps and paired schedule receipts."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import random
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from workstreams.reproduction.rep002.recipe import P, encoded, immutable, jobs, sha, emit
from scripts.run_language_distillation import verified_sources
from qrkd.language_eval import canonical_text
from qrkd.language_training import TrainConfig, TrainDocuments, Cursor


def source_rows(path):
    with path.open("rb") as handle:
        for line in handle:
            yield json.loads(line)


def census(path, split, tokenizer):
    records, text_by_key, representatives = [], {}, {}
    ids = set()
    for row in source_rows(path):
        name, group = row["document_id"], row["source_group"]
        if row["split"] != split or name in ids or not group:
            raise ValueError("Wrong split, duplicate row ID or absent source group")
        ids.add(name)
        text = canonical_text(row["text"])
        key = hashlib.sha256(text.encode()).hexdigest()
        records.append({"id": name, "group": group, "text_sha256": key})
        if text.strip():
            if key in text_by_key and text_by_key[key] != text:
                raise ValueError("Digest collision")
            text_by_key[key] = text
            representatives[key] = min(representatives.get(key, name), name)
    lengths = {key: len(tokenizer.encode(text, add_special_tokens=False).ids) for key, text in text_by_key.items()}
    for r in records:
        key = r["text_sha256"]
        r.update(representative=representatives.get(key), tokens=lengths.get(key, 0),
                 owned=max(0, lengths.get(key, 0)-1), reason=("blank" if key not in lengths else
                 "no next-token target" if lengths[key] < 2 else None))
    return records


def schedule(rows, docs, cfg):
    lengths = {r["id"]: r["tokens"] for r in rows if r["id"] == r["representative"]}
    if sorted(lengths) != list(docs.offsets):
        raise ValueError("Independent representative IDs differ from trainer")
    facts = []
    for seed in P["paired_seeds"]:
        cfg_seed = TrainConfig(**dict(asdict(cfg), seed=seed))
        digest = hashlib.sha256()
        windows = owned = 0
        for epoch in range(cfg.epochs):
            names = sorted(lengths)
            random.Random(f"language-order-v1/{seed}/{epoch}").shuffle(names)
            if names != docs._epoch_order(seed, epoch, True):
                raise ValueError("Document schedule differs from trainer")
            for name in names:
                size = lengths[name]
                for j in range(math.ceil(max(0, size-1)/cfg.stride)):
                    end = min(size, cfg.context+j*cfg.stride)
                    first = 1+j*cfg.stride
                    start = max(0, end-cfg.context)
                    digest.update(encoded([epoch, name, start, end, first]))
                    windows += 1
                    owned += end-first
            # Exercise the actual tokenizer/window cursor at both endpoints in every epoch.
            for index in {0, len(names)-1}:
                cursor = Cursor(epoch, index, 0)
                batch, next_cursor = docs.batch(cursor, cfg_seed)
                again, next_again = docs.batch(Cursor(**asdict(cursor)), cfg_seed)
                if batch != again or next_cursor != next_again:
                    raise ValueError("Cursor replay differs")
                if lengths[names[index]] > 1:
                    w = batch[0]
                    if (w.document_id, w.epoch, w.start, w.end, w.first_target) != (
                            names[index], epoch, 0, min(cfg.context, lengths[names[index]]), 1):
                        raise ValueError("Independent window prediction differs")
        facts.append({"seed": seed, "order_sha256": digest.hexdigest(), "windows": windows,
                      "steps": math.ceil(windows/cfg.batch_rows), "owned": owned,
                      "shared_by": P["arm_order"]})
    return facts


def run(canonical, output):
    manifest = emit(output)
    by_corpus = {}
    for corpus, spec in P["datasets"].items():
        model = canonical / P["teacher"]["relative_model"]
        directory = canonical / spec["source"]
        train_path, tokenizer, source = verified_sources(model, directory, corpus)
        cfg = TrainConfig(**next(cfg for _, _, cfg in jobs() if cfg["corpus"] == corpus))
        docs = TrainDocuments(train_path, lambda t: tokenizer.encode(t, add_special_tokens=False).ids)
        splits, groups = {}, []
        for side, flag in (("train", "train"), ("development", "validation")):
            path = directory / spec[side]
            if sha(path) != spec[side+"_sha256"]:
                raise ValueError("Partition digest differs")
            rows = census(path, flag, tokenizer)
            reps = [r for r in rows if r["representative"] == r["id"]]
            counts = (len(rows), len(reps), sum(r["owned"] for r in reps))
            if counts != (spec["physical_"+side], spec["unique_"+side], spec[side+"_targets"]):
                raise ValueError((side, counts))
            unique_groups = {r["group"] for r in rows}
            groups.append(unique_groups)
            splits[side] = {"physical": counts[0], "unique": counts[1], "groups": len(unique_groups),
                            "unique_targets": counts[2], "physical_targets": sum(r["owned"] for r in rows),
                            "zero_target_reasons": dict(Counter(r["reason"] for r in rows if r["reason"])),
                            "ordered_alias_sha256": immutable(output / (corpus+"-"+side+"-aliases.json"), rows)}
            if side == "train":
                plans = schedule(rows, docs, cfg)
                if any(p["owned"] != cfg.epochs*counts[2] for p in plans):
                    raise ValueError("Window exposure differs")
        if groups[0] & groups[1]:
            raise ValueError("Source groups cross training and development")
        by_corpus[corpus] = {"source": source, "splits": splits, "plans": plans}
    output_data = {"datasets": by_corpus, "queue_sha256": sha(output/"queue.json"),
                   "fits": len(manifest["jobs"]), "official_rows_opened": 0, "model_forwards": 0}
    immutable(output / "census.json", output_data)
    return output_data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(run(a.canonical, a.output)["queue_sha256"], flush=True)
