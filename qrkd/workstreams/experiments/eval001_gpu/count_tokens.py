"""Count valid per-document training targets for the local GPT-2 cost inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd.cli import sha256, write_json
from qrkd.language_eval import canonical_text


def count(path, tokenizer):
    seen = set()
    docs, tokens, targets = 0, 0, 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError(f"Split is not training: {row['document_id']}")
            text = canonical_text(row["text"])
            if not text.strip() or text in seen:
                continue
            seen.add(text)
            n = len(tokenizer.encode(text, add_special_tokens=False).ids)
            docs += 1
            tokens += n
            targets += max(0, n-1)
    return {"unique_eligible_documents": docs, "tokens_without_bos_eos": tokens, "valid_next_token_targets": targets}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--language", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    t0 = time.perf_counter()
    sources = json.loads((args.language / "manifest.json").read_text(encoding="utf-8"))
    vocab = args.model / "tokenizer.json"
    acquisition = json.loads((args.model.parent / "acquisition.json").read_text(encoding="utf-8"))
    if sha256(vocab) != acquisition["files"]["tokenizer.json"]["sha256"]:
        raise ValueError("Tokenizer identity mismatch.")
    tokenizer = Tokenizer.from_file(str(vocab))
    totals = {}
    for key, meta in sources["corpora"].items():
        prepared = meta["prepared_splits"]["train"]
        path = args.language / "prepared" / prepared["path"]
        if sha256(path) != prepared["sha256"]:
            raise ValueError(f"Training input bytes mismatch: {key}")
        totals[key] = {**count(path, tokenizer), "train_sha256": prepared["sha256"],
                       "corpus_id": meta["corpus_id"], "revision": meta["revision"]}
    write_json(args.output, {
        "scope":"Pinned prepared training documents only, canonical-text exact dedup, no BOS/EOS, one excluded initial position per document.",
        "tokenizer_id":acquisition["model_id"], "tokenizer_revision":acquisition["revision"],
        "tokenizer_sha256":sha256(vocab), "counts":totals, "wall_seconds":time.perf_counter()-t0,
        "command_argv":[sys.executable,"-B","-X","utf8",*sys.argv],
    })


if __name__ == "__main__":
    main()
