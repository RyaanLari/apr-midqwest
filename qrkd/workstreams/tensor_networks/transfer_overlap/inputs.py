"""Load the six authorized text partitions and recover canonical GPT-2 coordinates."""
import hashlib
import json
import os
import unicodedata
from array import array
from dataclasses import dataclass
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from tokenizers import Tokenizer


NAMES = ("wikitext2.train", "wikitext2.dev", "ptb.train", "ptb.dev", "imdb.train", "imdb.dev")
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def normalized(s):
    return unicodedata.normalize("NFC", s.replace("\r\n", "\n").replace("\r", "\n"))


def read(p):
    return json.loads(p.read_bytes())


def dump(p, value):
    p.write_bytes((json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


@dataclass(slots=True)
class Doc:
    lane: int
    text: str
    group: str
    start: int
    length: int
    physical: int
    selected: int


def load(root):
    artifacts = root / "artifacts"
    rep = artifacts / "rep002-p1-prep-20261122"
    p1 = artifacts / "proto001-group-ledger-v1/language"
    imdb = artifacts / "proto001-imdb-movie-groups-v2/ledger"
    w2 = artifacts / "proto001-wikitext-articles-v2"
    g2 = artifacts / "proto001-full-train-dev-g2"
    hashes = {}

    def check(p, expected=None):
        actual = digest(p.read_bytes())
        if expected is not None and actual != expected:
            raise ValueError(f"Source SHA mismatch: {p.name}")
        hashes[p.relative_to(artifacts).as_posix()] = actual
        return p

    tok = Tokenizer.from_file(str(check(artifacts / "spec002-language-sources-20261122T045645Z/prepared/gpt2-tokenizer/tokenizer.json", TOKENIZER)))
    census = read(check(rep / "census.json"))["datasets"]
    full_g = read(check(g2 / "manifest.json"))["corpora"]
    full_w = read(check(w2 / "manifest.json"))
    selected_sources = {
        "wikitext2": (w2, read(check(w2 / "language-manifest.json"))["namespaces"]["wikitext2"]),
        "ptb": (p1, read(check(p1 / "language-manifest.json"))["namespaces"]["ptb"]),
        "imdb": (imdb, read(check(imdb / "manifest.json"))["namespace"]),
    }
    docs, stream, totals = [], array("H"), {}
    for lane, name in enumerate(NAMES):
        corpus, side = name.split(".")
        split = "development" if side == "dev" else "train"
        spec = census[corpus]["splits"][split]
        aliases = read(check(rep / f"{corpus}-{split}-aliases.json", spec["ordered_alias_sha256"]))
        by_id = {r["id"]: r for r in aliases}
        full_dir = w2 if corpus == "wikitext2" else g2
        full = full_w["partitions"][side]["full_corpus"] if corpus == "wikitext2" else full_g[corpus]["partitions"][side]
        f = check(full_dir / full["name"], full["sha256"])
        directory, manifest = selected_sources[corpus]
        short = directory / f"{corpus}.{side}.jsonl"
        selected = {}
        with check(short, manifest["files"][short.name]).open("rb") as handle:
            for line in handle:
                row = json.loads(line)
                identifier = row["document_id"]
                a = by_id[identifier]
                assert identifier not in selected and a["group"] == row["source_group"]
                assert digest(normalized(row["text"]).encode()) == a["text_sha256"]
                selected[identifier] = a["text_sha256"]
        by_text = {}
        physical = set()
        with f.open("rb") as handle:
            for line in handle:
                row = json.loads(line)
                identifier = row["document_id"]
                text = normalized(row["text"])
                h = digest(text.encode())
                a = by_id[identifier]
                assert row["split"] == ("validation" if side == "dev" else "train")
                assert a["group"] == row["source_group"] and a["text_sha256"] == h
                assert identifier not in physical
                physical.add(identifier)
                if h not in by_text:
                    ids = tok.encode(text, add_special_tokens=False).ids if text.strip() else []
                    assert len(ids) == a["tokens"] and max(0, len(ids)-1) == a["owned"]
                    d = Doc(lane, h, a["group"], len(stream), len(ids), 0, 0)
                    stream.extend(ids)
                    docs.append(d)
                    by_text[h] = d
                d = by_text[h]
                assert d.length == a["tokens"] and d.group == a["group"]
                d.physical += 1
                d.selected += identifier in selected
        assert physical == set(by_id) and set(selected) <= physical
        group = list(by_text.values())
        t = {kind: {"records": sum(mult(d) for d in group),
                    "groups": len({d.group for d in group if mult(d)}),
                    "targets": sum(mult(d)*max(0,d.length-1) for d in group)}
             for kind, mult in (("unique", lambda d: 1), ("physical", lambda d:d.physical),
                                ("p1_unique", lambda d:int(bool(d.selected))), ("p1_physical", lambda d:d.selected))}
        for k in ("physical","unique"):
            assert t[k]["records"] == spec[k] and t[k]["targets"] == spec[k+"_targets"]
        assert t["unique"]["groups"] == spec["groups"]
        assert t["p1_physical"]["records"]==manifest["selected"][side]["physical_rows"]
        assert t["p1_physical"]["groups"]==manifest["selected"][side]["unique_groups"]
        totals[name] = t
        print(name,t["unique"]["records"],t["unique"]["targets"],flush=True)
    lanes = [{d.text for d in docs if d.lane==i} for i in range(len(NAMES))]
    totals["whole_normalized_cross_lane_digest_counts"] = {
        NAMES[i]+"/"+NAMES[j]:len(lanes[i] & lanes[j]) for i in range(6) for j in range(i+1,6)}
    return docs, np.frombuffer(stream, dtype=np.uint16), tok, totals, hashes
