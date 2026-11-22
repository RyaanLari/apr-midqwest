"""Construct P1 document identity ledgers and train/dev subsets from pinned sources."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from workstreams.classical_baselines.language_sources import sources
from workstreams.reviewer.proto001 import rules
from .ledger import file_hash, write_json, write_namespace

ROOT = Path(__file__).resolve().parents[2]


def wiki_test(path):
    """Match SPEC-002 top-level heading spans on the official test transport."""
    from pyarrow.parquet import ParquetFile

    lines = []
    first = None
    count = 0
    for count, row in enumerate(sources.parquet_rows(path, ["text"]), start=1):
        text = row["text"]
        if sources.ARTICLE_HEADING.fullmatch(text.rstrip("\r\n")):
            if lines:
                yield f"wikitext2:test:row{first}", "".join(lines)
            first, lines = count, []
        if first is not None:
            lines.append(text if text.endswith("\n") else text + "\n")
        elif text.strip():
            raise ValueError("Nonempty WikiText test preamble")
    if not lines or count != ParquetFile(path).metadata.num_rows:
        raise ValueError("Incomplete official WikiText transport")
    yield f"wikitext2:test:row{first}", "".join(lines)


def records(corpus, train_dir, test_dir):
    if corpus == "imdb":
        for split, directory in (("train", train_dir), ("test", test_dir)):
            path = directory / f"imdb-{split}.parquet"
            for i, row in enumerate(sources.parquet_rows(path, ["text"])):
                text = row["text"]
                key = rules.text_key(text)
                lane = "dev" if split == "train" and int(key[:16], 16) % 10 == 0 else split
                yield f"imdb:published-{split}:row{i}", text, lane
        return
    for split in ("train", "dev", "test"):
        directory = test_dir if split == "test" else train_dir
        if corpus == "ptb":
            rows = sources.ptb_sentences(directory / f"ptb-{split}.txt", split)
        else:
            path = directory / f"wikitext2-{split}.parquet"
            rows = wiki_test(path) if split == "test" else sources.wikitext_articles(path, split)
        for identity, text in rows:
            yield identity, text, split


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("science_inputs", type=Path)
    p.add_argument("official_inputs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    started = datetime.now(timezone.utc).isoformat()
    training_sources = json.loads((args.science_inputs / "retrieval.json").read_bytes())
    test_sources = json.loads((args.official_inputs / "retrieval.json").read_bytes())["files"]
    if len(test_sources) != 3 or not all(s.get("upstream_digest_verified") for s in test_sources.values()):
        raise ValueError("Official file reference digests are required")
    manifests = {}
    cross = defaultdict(set)
    for name in ("wikitext2", "ptb", "imdb"):
        ext = "txt" if name == "ptb" else "parquet"
        splits = ("train", "test") if name == "imdb" else ("train", "dev", "test")
        digests = {}
        for partition in splits:
            relative = f"{name}-{partition}.{ext}"
            directory = args.official_inputs if partition == "test" else args.science_inputs / "raw"
            source = (test_sources if partition == "test" else training_sources)[relative]
            if not source["accepted"] or file_hash(directory / relative) != source["sha256"]:
                raise ValueError(f"Source verification failed for {relative}")
            digests[relative] = source["sha256"]
        inputs = []
        eligible_text = {}
        for identity, text, split in records(name, args.science_inputs / "raw", args.official_inputs):
            key = rules.text_key(text)
            inputs.append({"id": identity, "split": split, "content": key})
            cross[key].add((name, split))
            if split != "test":
                eligible_text[identity] = (text, key)
        manifest = write_namespace(args.output, name, inputs, digests, vision=False, include_test=True)
        # P1 gives priority to fit groups on train/dev overlap. Reconstruct from
        # raw corpus rows so PTB lines omitted by the separate SPEC-002 study exist.
        selected = json.loads((args.output / f"{name}.selected.json").read_bytes())
        for lane in ("train", "dev"):
            path = args.output / f"{name}.{lane}.jsonl"
            with path.open("x", encoding="utf8", newline="\n") as handle:
                for identity in selected[lane]:
                    text, group = eligible_text[identity]
                    entry = {"document_id":identity, "source_group":group,
                             "split":"validation" if lane == "dev" else "train", "text":text}
                    handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            manifest["files"][path.name] = file_hash(path)
        manifests[name] = manifest
    shared = {key: sorted(values) for key, values in cross.items() if len({x[0] for x in values}) > 1}
    cross_path = args.output / "cross-corpus-content.json"
    write_json(cross_path, shared)
    write_json(args.output / "language-manifest.json", {
        "protocol": "PROTO-001-P1+A1", "operation": "document identity allocation",
        "code": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "source_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in (
            Path(__file__), ROOT / "research/custody/ledger.py", ROOT/"workstreams/reviewer/proto001/rules.py",
            ROOT / "workstreams/classical_baselines/language_sources/sources.py")},
        "started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "official_test_identities": True, "label_columns_selected": [], "scored_examples": 0,
        "model_calls": 0, "namespaces": manifests,
        "cross_corpus_shared_normalized_digest_count": len(shared),
        "cross_corpus_file_sha256": file_hash(cross_path),
        "release": "Check cross-corpus digest concordance against all prior accesses at transfer release.",
        "provenance_limitations": [
            "The mirrors expose article spans, PTB lines and reviews. Additional author, PTB article and review-subject links are unavailable.",
            "Public teacher pretraining can overlap the sources. Its complete membership is unavailable.",
        ],
    })
    print(json.dumps({k: v["selected"] for k,v in manifests.items()}))


if __name__ == "__main__":
    main()
