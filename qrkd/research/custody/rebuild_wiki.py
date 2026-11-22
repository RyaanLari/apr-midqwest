"""Versioned WikiText-2 boundary repair, eligibility ledger and downstream audit."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from workstreams.classical_baselines.language_sources import sources
from workstreams.reviewer.proto001 import rules
from .ledger import file_hash, write_json, write_namespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qrkd.wikitext_articles import TITLE_ROW, articles


def document(identity, text, split):
    return {"document_id": identity, "source_group": rules.text_key(text),
            "split": "validation" if split == "dev" else split, "text": text}


def write_documents(path, records):
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {"documents": len(records), "bytes": path.stat().st_size, "sha256": file_hash(path)}


def bank_check(bank, doc_records, crosswalk, tokenizer):
    cohorts = {}
    parents = {}
    for cohort in ("fit", "validation", "late", "trajectory"):
        source = bank / f"{cohort}.prefixes.json"
        items = json.loads(source.read_bytes())
        detail = []
        for item in items:
            previous = item["document_id"]
            mapping = crosswalk[previous]
            current = doc_records[mapping["parent"]]
            tokens = tokenizer.encode(current["text"], add_special_tokens=False).ids
            n = len(item["prefix"])
            detail.append({"old_id": previous, "parent": mapping["parent"],
                           "same_complete_text": sha256(current["text"].encode()).hexdigest() == item["text_sha256"],
                           "same_prefix_from_article_start": tokens[:n] == item["prefix"],
                           "prefix_tokens": n})
        parents[cohort] = {r["parent"] for r in detail}
        cohorts[cohort] = {"source_sha256": file_hash(source), "items": detail,
                           "distinct_whole_articles": len(parents[cohort]),
                           "prefix_mismatches": sum(not r["same_prefix_from_article_start"] for r in detail),
                           "changed_complete_texts": sum(not r["same_complete_text"] for r in detail)}
    overlaps = {f"{a}/{b}": sorted(parents[a] & parents[b])
                for a in parents for b in parents if a < b}
    return {"cohorts": cohorts, "whole_article_intersections": overlaps}


def main():
    from tokenizers import Tokenizer
    from pyarrow.parquet import ParquetFile
    p = ArgumentParser(description=__doc__)
    p.add_argument("old_language", type=Path)
    p.add_argument("official_language", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    registry = json.loads((args.old_language / "retrieval.json").read_bytes())
    official = json.loads((args.official_language / "retrieval.json").read_bytes())["files"]
    token_file = args.old_language / "prepared/gpt2-tokenizer/tokenizer.json"
    if file_hash(token_file) != registry["tokenizer.json"]["sha256"]:
        raise ValueError("Tokenizer identity differs from the pinned acquisition")
    tokenizer = Tokenizer.from_file(str(token_file))
    counts = {"train": 600, "dev": 60, "test": 60}
    inputs, full, details, crosswalk, digests = [], {}, {}, {}, {}
    for split, expected in counts.items():
        filename = f"wikitext2-{split}.parquet"
        raw = (args.official_language if split == "test" else args.old_language / "raw") / filename
        origin = (official if split == "test" else registry)[filename]
        if file_hash(raw) != origin["sha256"] or (split == "test" and not origin["upstream_digest_verified"]):
            raise ValueError(f"Unverified transport source for {split}")
        digests[filename] = file_hash(raw)
        rows = [item["text"] for item in sources.parquet_rows(raw, ["text"])]
        parsed = list(articles(rows))
        starts = {a.first_row for a in parsed}
        if len(parsed) != expected or len(rows) != ParquetFile(raw).metadata.num_rows:
            raise ValueError(f"Article or transport count mismatch for {split}")
        broad = {i for i,t in enumerate(rows, start=1) if TITLE_ROW.fullmatch(t.rstrip("\r\n"))}
        partition = []
        for article in parsed:
            identity = f"wikitext2:{split}:row{article.first_row}"
            content = rules.text_key(article.text)
            inputs.append({"id": identity, "split": split, "content": content,
                           "provenance": ["wikitext2-title:" + rules.text_key(article.heading)]})
            if split != "test":
                full[identity] = document(identity, article.text, split)
                partition.append(full[identity])
            for legacy in sorted(n for n in broad if article.first_row <= n <= article.last_row):
                crosswalk[f"wikitext2:{split}:row{legacy}"] = {
                    "parent": identity, "parent_first_row": article.first_row, "parent_last_row": article.last_row}
        info = {"transport_shape_headings": len(broad), "whole_articles": len(parsed),
                "transport_rows": len(rows), "inside_article_rows": sorted(broad - starts),
                "unassigned_nonempty_rows": 0}
        if split != "test":
            name = f"wikitext2-full-{split}.jsonl"
            info["full_corpus"] = {"name": name, **write_documents(args.output / name, partition)}
            info["full_corpus"]["gpt2_targets_without_specials"] = sum(
                max(0, len(tokenizer.encode(d["text"], add_special_tokens=False).ids) - 1) for d in partition)
            with (args.old_language / f"prepared/wikitext2-{split}.jsonl").open(encoding="utf8") as h:
                old = [json.loads(line) for line in h]
            info["v1_gpt2_targets_without_specials"] = sum(
                max(0, len(tokenizer.encode(d["text"], add_special_tokens=False).ids) - 1) for d in old)
        details[split] = info
    ns = write_namespace(args.output, "wikitext2", inputs, digests, vision=False, include_test=True)
    selected = json.loads((args.output / "wikitext2.selected.json").read_bytes())
    for lane in ("train", "dev"):
        path = args.output / f"wikitext2.{lane}.jsonl"
        write_documents(path, [full[identity] for identity in selected[lane]])
        ns["files"][path.name] = file_hash(path)
    write_json(args.output / "legacy-to-article.json", crosswalk)
    write_json(args.output / "bank-prefix-audit.json", bank_check(args.bank, full, crosswalk, tokenizer))
    manifest = {
        "protocol": "SPEC-002-W2/P1", "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(), "code": code_commit, "namespace": ns,
        "source_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in
                          (Path(__file__), ROOT / "src/qrkd/wikitext_articles.py", ROOT / "research/custody/ledger.py")},
        "dataset_revision": sources.WIKI_REV, "tokenizer_sha256": file_hash(token_file),
        "partitions": details, "crosswalk_sha256": file_hash(args.output / "legacy-to-article.json"),
        "bank_audit_sha256": file_hash(args.output / "bank-prefix-audit.json"),
        "source_counts": "https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset",
        "official_test_use": "identity, source-row structure and grouping only; no tokenization, model calls or scores",
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps({k: [v["whole_articles"], len(v["inside_article_rows"])] for k,v in details.items()}))


if __name__ == "__main__":
    main()
