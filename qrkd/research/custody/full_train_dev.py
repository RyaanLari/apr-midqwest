"""Materialize all eligible PTB and IMDb train/dev rows under the reviewed P1 groups."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer

from .check_release_index import BASE, CUSTODY, LEDGERS, digest
from .ledger import write_json
from .rebuild_wiki import write_documents
from workstreams.classical_baselines.language_sources import sources
from workstreams.reviewer.proto001 import rules

sys.path.insert(0, str(BASE / "src"))
from qrkd.language_eval import canonical_text


def transport(raw, name):
    if name == "ptb":
        for split in ("train", "dev"):
            yield from sources.ptb_sentences(raw / f"ptb-{split}.txt", split)
    else:
        for index, row in enumerate(sources.parquet_rows(raw / "imdb-train.parquet", ["text"])):
            yield f"imdb:published-train:row{index}", row["text"]


def token_counts(documents, tokenizer):
    # TrainDocuments keeps a single representative per exact canonical string.
    # Physical counts are reported separately so the effect can be audited.
    seen = set()
    counts = Counter()
    for item in documents:
        text = canonical_text(item["text"])
        key = sha256(text.encode("utf8")).digest()
        n = max(0, len(tokenizer.encode(text, add_special_tokens=False).ids) - 1)
        counts["all_physical_targets"] += n
        if key not in seen:
            seen.add(key)
            counts["exact_unique_text_targets"] += n
    return {**counts, "exact_unique_nonempty_texts": len(seen)}


def materialize(raw, name, output, tokenizer):
    source = CUSTODY / LEDGERS[name]
    manifest = json.loads(source.read_bytes())
    ns = manifest["namespaces"]["ptb"] if name == "ptb" else manifest["namespace"]
    ledger = source.with_name(f"{name}.rows.jsonl.gz")
    if digest(ledger) != ns["files"][ledger.name]:
        raise ValueError(f"{name} identity ledger hash differs")
    file_names = ["ptb-train.txt", "ptb-dev.txt"] if name == "ptb" else ["imdb-train.parquet"]
    inputs = {filename: digest(raw / filename) for filename in file_names}
    if any(ns["sources"][key] != value for key, value in inputs.items()):
        raise ValueError(f"{name} raw train/dev source differs")
    with gzip.open(ledger, "rt", encoding="utf8") as stream:
        known = {r["id"]: r for r in map(json.loads, stream) if r["split"] in ("train", "dev")}
    packets = {"train": [], "dev": []}
    excluded = 0
    for identity, text in transport(raw, name):
        row = known.pop(identity)
        if rules.text_key(text) != row["content"]:
            raise ValueError(f"Source text differs for {identity}")
        lane = row["lane"]
        if lane == "excluded_known_overlap":
            excluded += 1
            continue
        packets[lane].append({"document_id": identity, "source_group": row["component"],
                              "split": "train" if lane == "train" else "validation", "text": text})
    if known:
        raise ValueError(f"{name} has unmaterialized public train/dev rows")
    groups = {lane: {row["source_group"] for row in items} for lane, items in packets.items()}
    if groups["train"] & groups["dev"]:
        raise ValueError(f"An eligible train/dev component crosses lanes in {name}")
    result = {}
    for lane, items in packets.items():
        if len(items) != ns["rows_per_lane"][lane]:
            raise ValueError(f"Incomplete {name}/{lane} source membership")
        filename = f"{name}-full-{lane}.jsonl"
        result[lane] = {"name": filename, **write_documents(output / filename, items),
                        "source_groups": len(groups[lane]), **token_counts(items, tokenizer)}
    return {"ledger_sha256": digest(ledger), "source_manifest": source.relative_to(BASE).as_posix(),
            "source_manifest_sha256": digest(source), "raw_train_dev_sha256": inputs,
            "source_revision": sources.CORPORA[name][1], "excluded_public_train_dev": excluded,
            "partitions": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_train_dev", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer_hash = digest(args.tokenizer)
    audit = json.loads((BASE / "research/evidence/SPEC-002-W2.json").read_bytes())
    if tokenizer_hash != audit["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from audited GPT-2 input")
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    result = {name: materialize(args.raw_train_dev, name, args.output, tokenizer)
              for name in ("ptb", "imdb")}
    write_json(args.output / "manifest.json", {
        "protocol": "PROTO-001-P1/A1 complete train/dev with IMDb G2 source groups",
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip(),
        "code_sha256": digest(Path(__file__)), "tokenizer_sha256": tokenizer_hash,
        "corpora": result, "official_test_transports_opened": 0, "model_score_calls": 0,
    })


if __name__ == "__main__":
    main()
