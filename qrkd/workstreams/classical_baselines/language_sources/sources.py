"""Acquire pinned train/dev inputs and export a document-boundary pilot packet."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
PTB_REV = "76870253cfca069477f06b7056af87f98490b6eb"
IMDB_REV = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
GPT2_REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

WIKI = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{WIKI_REV}"
PTB = f"https://raw.githubusercontent.com/wojzaremba/lstm/{PTB_REV}"
IMDB = f"https://huggingface.co/datasets/stanfordnlp/imdb/resolve/{IMDB_REV}"
GPT2 = f"https://huggingface.co/openai-community/gpt2/resolve/{GPT2_REV}"
SOURCES = {
    "wikitext2-train.parquet": f"{WIKI}/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    "wikitext2-dev.parquet": f"{WIKI}/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    "wikitext2-card.md": f"{WIKI}/README.md",
    "ptb-train.txt": f"{PTB}/data/ptb.train.txt",
    "ptb-dev.txt": f"{PTB}/data/ptb.valid.txt",
    "ptb-mirror-license.txt": f"{PTB}/LICENSE",
    "ptb-mirror-readme.md": f"{PTB}/README.md",
    "imdb-train.parquet": f"{IMDB}/plain_text/train-00000-of-00001.parquet",
    "imdb-card.md": f"{IMDB}/README.md",
    **{name: f"{GPT2}/{name}" for name in (
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    )},
}

CORPORA = {
    "wikitext2": ("Salesforce/wikitext:wikitext-2-raw-v1", WIKI_REV),
    "ptb": ("wojzaremba/lstm:data/word-level-ptb", PTB_REV),
    "imdb": ("stanfordnlp/imdb:plain_text:train-sourced-dev-v1", IMDB_REV),
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
ARTICLE_HEADING = re.compile(r"^[ \t]*=[ \t]+[^=\r\n].*?[ \t]+=[ \t]*$")
MAX_BYTES = 27_000_000


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def commit_id():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def write_json(path, payload):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_identity(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": file_digest(stream)}


def file_digest(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def fetch(directory, name, url):
    """Persist independently bounded transfers, recording failures without secrets."""
    started = time.monotonic()
    record = {"url": url, "utc_started": utc_now()}
    partial = directory / (name + ".partial")
    try:
        request = Request(url, headers={"User-Agent": "QRKD-public-language-input-audit/1.0"})
        with urlopen(request, timeout=25) as response:
            record.update(
                http_status=response.status, final_host=urlsplit(response.geturl()).hostname,
                etag=response.headers.get("ETag"), content_type=response.headers.get("Content-Type"),
            )
            with partial.open("wb") as stream:
                byte_count = 0
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    byte_count += len(chunk)
                    if byte_count > MAX_BYTES:
                        raise ValueError("Response exceeds the per-file limit")
                    stream.write(chunk)
        if name.endswith(".parquet"):
            with partial.open("rb") as stream:
                prefix = stream.read(4)
                stream.seek(-4, os.SEEK_END)
                if prefix != b"PAR1" or stream.read() != b"PAR1":
                    raise ValueError("Missing Parquet file markers")
        else:
            value = partial.read_text(encoding="utf-8")
            if not value.strip() or value.lstrip().startswith(("<!DOCTYPE html", "<html")):
                raise ValueError("Unexpected empty or HTML response")
            if name.endswith(".json"):
                json.loads(value)
        partial.rename(directory / name)
        record.update(accepted=True, **file_identity(directory / name))
    except HTTPError as error:
        record.update(accepted=False, http_status=error.code, failure=error.reason)
    except URLError as error:
        record.update(accepted=False, failure=str(error.reason))
    except (OSError, ValueError) as error:
        record.update(accepted=False, failure=str(error))
    if partial.exists():
        record["partial"] = {"name": partial.name, **file_identity(partial)}
    record["elapsed_seconds"] = time.monotonic() - started
    print(name, record.get("http_status"), record["accepted"], record.get("failure", ""), flush=True)
    return record


def parquet_rows(path, columns):
    from pyarrow.parquet import ParquetFile

    parquet = ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=512, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def wikitext_articles(path, split):
    lines = []
    first = None
    row_count = 0
    preamble_rows = 0
    for row_count, row in enumerate(parquet_rows(path, ["text"]), start=1):
        text = row["text"]
        if ARTICLE_HEADING.fullmatch(text.rstrip("\r\n")):
            if lines:
                yield f"wikitext2:{split}:row{first}", "".join(lines)
            first, lines = row_count, []
        if first is not None:
            lines.append(text if text.endswith("\n") else text + "\n")
        elif text.strip():
            raise ValueError("Encountered nonempty WikiText content before the first article heading")
        else:
            preamble_rows += 1
    if lines:
        yield f"wikitext2:{split}:row{first}", "".join(lines)
    expected_rows = {"train": 36_718, "dev": 3_760}
    if row_count != expected_rows[split]:
        raise ValueError(f"Unexpected WikiText row count: {row_count}")
    print(f"WikiText {split} transport rows {row_count}, leading blank rows omitted {preamble_rows}")


def ptb_sentences(path, split):
    with path.open(encoding="utf-8", newline="") as stream:
        for line_id, line in enumerate(stream, start=1):
            text = line.removesuffix("\n").removesuffix("\r")
            if not text.strip():
                raise ValueError(f"Unexpected blank PTB line {line_id}")
            yield f"ptb:{split}:line{line_id}", text


def text_key(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    if not normalized:
        raise ValueError("Document text must have nonempty normalized content")
    return sha256(normalized.encode("utf-8")).hexdigest()


def imdb_split(documents):
    train, dev = [], []
    published_labels = Counter()
    for index, row in enumerate(documents):
        text, label = row["text"], row["label"]
        if label not in (0, 1):
            raise ValueError(f"Unexpected IMDb label at training row {index}")
        published_labels[label] += 1
        key = text_key(text)
        destination = dev if int(key[:16], 16) % 10 == 0 else train
        destination.append((f"imdb:published-train:row{index}", text))
    if published_labels != {0: 12_500, 1: 12_500}:
        raise ValueError(f"Unexpected source IMDb label counts: {published_labels}")
    return train, dev


def overlap(train, dev, key):
    train_counts = Counter(key(text) for _, text in train)
    dev_counts = Counter(key(text) for _, text in dev)
    shared = train_counts.keys() & dev_counts.keys()
    return {
        "unique_train": len(train_counts), "unique_dev": len(dev_counts),
        "shared_keys": len(shared), "train_records_on_shared_keys": sum(train_counts[k] for k in shared),
        "dev_records_on_shared_keys": sum(dev_counts[k] for k in shared),
    }


def dump_documents(output, corpus, split, documents):
    path = output / f"{corpus}-{split}.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for name, text in documents:
            record = {
                "document_id": name, "source_group": text_key(text),
                "split": "validation" if split == "dev" else split, "text": text,
            }
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {"path": path.name, "documents": len(documents), **file_identity(path)}


def prepare_corpus(output, corpus, train, dev):
    if not train or not dev:
        raise ValueError(f"{corpus} requires nonempty train and dev documents")
    normalized = overlap(train, dev, text_key)
    exact = overlap(train, dev, lambda text: sha256(text.encode("utf-8")).hexdigest())
    dev_keys = {text_key(text) for _, text in dev}
    prepared_train = [(name, text) for name, text in train if text_key(text) not in dev_keys]
    if overlap(prepared_train, dev, text_key)["shared_keys"]:
        raise ValueError(f"{corpus} retained cross-split duplicates")
    corpus_id, revision = CORPORA[corpus]
    record = {
        "corpus_id": corpus_id, "revision": revision,
        "pre_filter_documents": {"train": len(train), "dev": len(dev)},
        "duplicate_audit_before_filter": {"normalized_content": normalized, "exact_content": exact},
        "train_records_removed_for_dev_overlap": len(train) - len(prepared_train),
        "prepared_splits": {
            "train": dump_documents(output, corpus, "train", prepared_train),
            "dev": dump_documents(output, corpus, "dev", dev),
        },
    }
    if corpus == "ptb":
        record["legacy_whitespace_words_plus_eos_per_line"] = {
            split: sum(len(text.split()) + 1 for _, text in documents)
            for split, documents in (("train", train), ("dev", dev))
        }
    return record


def prepare_tokenizer(raw, prepared):
    vocabulary = read_json(raw / "vocab.json")
    definition = read_json(raw / "tokenizer.json")
    model = definition["model"]
    merges = (raw / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]
    json_merges = [" ".join(row) if isinstance(row, list) else row for row in model["merges"]]
    if model["vocab"] != vocabulary or merges != json_merges:
        raise ValueError("GPT-2 separate vocabulary and merges disagree with tokenizer.json")
    if len(vocabulary) != 50_257 or vocabulary.get("<|endoftext|>") != 50_256:
        raise ValueError("Unexpected GPT-2 vocabulary or end-of-text ID")
    added = [entry for entry in definition["added_tokens"] if entry["id"] == 50_256]
    if len(added) != 1 or added[0]["content"] != "<|endoftext|>" or not added[0]["special"]:
        raise ValueError("GPT-2 tokenizer.json lacks expected special entry")
    target = prepared / "gpt2-tokenizer"
    target.mkdir()
    for name in TOKENIZER_FILES:
        shutil.copyfile(raw / name, target / name)
    return {
        "id": "openai-community/gpt2", "revision": GPT2_REV, "directory": target.name,
        "vocabulary_size": len(vocabulary), "bpe_merge_count": len(merges),
        "eos_id": 50_256, "bos_id_default_in_hf_wrapper": 50_256, "configured_pad_id": None,
        "tokenizer_files": {name: file_identity(target / name) for name in TOKENIZER_FILES},
        "pilot_options": {"add_special_tokens": False, "add_prefix_space": False, "pad_id_if_needed": 50_256},
    }


def iter_documents(artifact, corpus, split):
    """Read only the manifest-listed train/dev split and verify its file identity."""
    if split not in {"train", "dev"}:
        raise ValueError("The offline pilot contains only train and dev")
    artifact = Path(artifact)
    manifest = read_json(artifact / "manifest.json")
    entry = manifest["corpora"][corpus]["prepared_splits"][split]
    path = artifact / "prepared" / entry["path"]
    if file_identity(path) != {key: entry[key] for key in ("bytes", "sha256")}:
        raise ValueError(f"Prepared data identity mismatch: {path.name}")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            expected_split = "validation" if split == "dev" else split
            if record["split"] != expected_split:
                raise ValueError(f"Unexpected split in {path.name}")
            yield record


def prepare_data(output, raw, ready):
    """Prepare available inputs independently, and record source-specific failures."""
    results, failed = {}, {}

    def wikitext():
        train = list(wikitext_articles(raw / "wikitext2-train.parquet", "train"))
        dev = list(wikitext_articles(raw / "wikitext2-dev.parquet", "dev"))
        if (len(train), len(dev)) != (629, 60):
            raise ValueError(f"Raw-v1 top-level-heading spans give {len(train)}/{len(dev)} documents")
        return train, dev

    def ptb():
        train = list(ptb_sentences(raw / "ptb-train.txt", "train"))
        dev = list(ptb_sentences(raw / "ptb-dev.txt", "dev"))
        if (len(train), len(dev)) != (42_068, 3_370):
            raise ValueError(f"Unexpected pinned PTB sentence count: {len(train)}/{len(dev)}")
        return train, dev

    groups = {
        "wikitext2": (("wikitext2-train.parquet", "wikitext2-dev.parquet"), wikitext),
        "ptb": (("ptb-train.txt", "ptb-dev.txt"), ptb),
        "imdb": (("imdb-train.parquet",), lambda: imdb_split(
            parquet_rows(raw / "imdb-train.parquet", ["text", "label"]),
        )),
    }
    for corpus, (required, load) in groups.items():
        try:
            if any(name not in ready for name in required):
                raise ValueError("One or more allowed source files were not retrieved")
            train, dev = load()
            results[corpus] = prepare_corpus(output, corpus, train, dev)
        except (ValueError, OSError, ImportError) as error:
            failed[corpus] = str(error)
    tokenizer = None
    if set(TOKENIZER_FILES).issubset(ready):
        try:
            tokenizer = prepare_tokenizer(raw, output)
        except (ValueError, OSError) as error:
            failed["gpt2"] = str(error)
    else:
        failed["gpt2"] = "One or more tokenizer files were not retrieved"
    return results, tokenizer, failed


def retain_verified_inputs(previous, raw):
    downloads = read_json(previous / "retrieval.json")
    audit = {}
    for name, url in SOURCES.items():
        recorded = downloads[name]
        if recorded["url"] != url or not recorded["accepted"]:
            raise ValueError(f"Previous retrieval did not accept the pinned source: {name}")
        source = previous / "raw" / name
        identity = {key: recorded[key] for key in ("bytes", "sha256")}
        if file_identity(source) != identity:
            raise ValueError(f"Previous retrieval digest mismatches: {name}")
        target = raw / name
        shutil.copyfile(source, target)
        if file_identity(target) != identity:
            raise ValueError(f"Verified source copy digest mismatches: {name}")
        audit[name] = {**recorded, "reused_from_run": previous.name}
    return audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="fresh output directory")
    parser.add_argument("--reuse-raw", type=Path, help="verified raw files from an existing retrieval")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    raw, prepared = directory / "raw", directory / "prepared"
    raw.mkdir()
    prepared.mkdir()
    started = utc_now()
    wall_start = time.monotonic()
    cpu_start = time.process_time()
    revision = commit_id()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    interpreter = sys.executable
    try:
        import pyarrow
    except ImportError:
        arrow = None
    else:
        pyarrow.set_cpu_count(1)
        pyarrow.set_io_thread_count(1)
        arrow = pyarrow.__version__
    if args.reuse_raw is None:
        downloads = {name: fetch(raw, name, url) for name, url in SOURCES.items()}
    else:
        downloads = retain_verified_inputs(args.reuse_raw.resolve(), raw)
    write_json(directory / "retrieval.json", downloads)
    available = {name for name, record in downloads.items() if record["accepted"]}
    corpora, tokenizer, failures = prepare_data(prepared, raw, available)
    write_json(directory / "manifest.json", {
        "run_id": directory.name, "parent_task_id": "SPEC-002", "question_id": "A04",
        "evidence": "public data provenance and deterministic parsing",
        "code_commit": revision, "dirty_status": dirty or None, "python": sys.version,
        "interpreter": interpreter, "pyarrow": arrow, "cpu_threads": 1,
        "started_utc": started, "finished_utc": utc_now(), "pid": os.getpid(),
        "wall_seconds": time.monotonic() - wall_start, "cpu_seconds": time.process_time() - cpu_start,
        "command": [interpreter, "-X", "utf8", *sys.argv],
        "retrieval": file_identity(directory / "retrieval.json"),
        "corpora": corpora, "tokenizer": tokenizer, "preparation_failures": failures,
        "retrieval_failures": sorted(set(downloads) - available),
        "holdout_files_requested": [], "model_weights_requested": [],
        "duplicate_policy": "NFC, Unicode casefold, collapse Unicode whitespace; retain within-split duplicates; development wins normalized cross-split collisions",
        "wikitext_boundaries": "top-level single-equals heading spans in pinned raw-v1 mirror; published Table 1 article count differs in train",
        "imdb_dev_rule": "first 16 hex digits of normalized text SHA-256, interpreted as unsigned integer, modulo 10 equals 0",
    })
    print("Prepared", sorted(corpora), "tokenizer", bool(tokenizer), "failures", failures, flush=True)
    return int(bool(failures) or set(downloads) != available)


if __name__ == "__main__":
    raise SystemExit(main())
