"""Quantify identity-only cross-split exceptions and verify every emitted packet file."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from research.custody.ledger import file_hash, write_json


def check(directory, output):
    manifest=json.loads((directory/"manifest.json").read_bytes())
    for name, expected in manifest["namespace"]["files"].items():
        if file_hash(directory/name)!=expected:
            raise ValueError(f"Changed packet file {name}")
    observed=defaultdict(lambda:defaultdict(list))
    with gzip.open(directory/"imdb.rows.jsonl.gz","rt",encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line)
            assert set(row)=={"id","split","content","provenance","component","lane"}
            split="test" if row["split"]=="test" else "train"
            for subject in row["provenance"]:
                observed[subject][split].append(row["id"])
    shared={k:dict(v) for k,v in observed.items() if len(v)==2}
    assert len(shared)==manifest["movie_ids_shared_by_original_published_splits"]
    ids=json.loads((directory/"imdb.selected.json").read_bytes())
    counts={}
    for lane in ("train","dev"):
        with (directory/f"imdb.{lane}.jsonl").open(encoding="utf8") as stream:
            docs=list(map(json.loads,stream))
        assert [r["document_id"] for r in docs]==ids[lane]
        assert all(set(r)=={"document_id","source_group","split","text"} and
                   r["document_id"].startswith("imdb:published-train:") for r in docs)
        counts[lane]=len(docs)
    write_json(output,{"manifest_sha256":file_hash(directory/"manifest.json"),"shared_original_subject_possible_hf_rows":shared,
                       "training_packet_ordered_id_count":counts,"official_text_or_label_fields_in_emitted_ledger":0})


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
