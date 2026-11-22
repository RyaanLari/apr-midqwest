"""Rebuild the reserved articles from the public training Parquet using their physical row owners."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["RAYON_NUM_THREADS"]="1"

import psutil
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def sha(b):
    return hashlib.sha256(b).hexdigest()


def wire_json(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path)
    p.add_argument("receipts",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cpu",type=int,default=6)
    args=p.parse_args()
    process=psutil.Process()
    assert args.cpu in process.cpu_affinity()
    process.cpu_affinity([args.cpu])
    roster=json.loads((args.receipts/"roster.json").read_bytes())
    exclusions=json.loads((args.receipts/"exclusions.json").read_bytes())
    origin=args.artifacts/"spec002-language-sources-20261122T045645Z"
    retrieval=json.loads((origin/"retrieval.json").read_bytes())
    file=origin/"raw/wikitext2-train.parquet"
    meta=retrieval[file.name]
    raw_sha=sha(file.read_bytes())
    assert meta["accepted"] and meta["sha256"]==raw_sha and meta["url"].endswith("/wikitext-2-raw-v1/train-00000-of-00001.parquet")
    rows=pq.read_table(file,columns=["text"],use_threads=False).column(0).to_pylist()
    assert len(rows)==36718
    heading=[]
    import re
    for j,line in enumerate(rows):
        if (re.fullmatch(r"=\s+[^=\r\n].*?\s+=",line.strip()) and (j==0 or not rows[j-1].strip())
                and j+1<len(rows) and not rows[j+1].strip()):
            heading.append(j)
    assert len(heading)==600
    bounds={f"wikitext2:train:row{a+1}":(a,b) for a,b in zip(heading,heading[1:]+[len(rows)])}
    eligible=set(bounds)-set(exclusions["candidate_exclusions"])
    assert len(eligible)==320
    ranking=sorted(eligible,key=lambda k:(hashlib.sha256(b"W2-FRESHDEV-PREP-v1\n"+k.encode()).digest(),k.encode()))
    assert not exclusions["candidate_pair_dedup_before_cutoff"]
    ordered=[r["document_id"] for r in roster["cases"]]
    assert ranking[:28]==ordered and roster["ordered_ids_sha256"]==sha(wire_json(ordered))
    tokenizer_path=origin/"prepared/gpt2-tokenizer/tokenizer.json"
    assert sha(tokenizer_path.read_bytes())==roster["tokenizer_sha256"]
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    owner=hashlib.sha256()
    owner.update(b"[")
    nt=0
    for r in roster["cases"]:
        k=r["document_id"];lo,hi=bounds[k]
        assert [lo+1,hi]==r["source_rows"]
        raw="".join(v if v.endswith("\n") else v+"\n" for v in rows[lo:hi])
        text=unicodedata.normalize("NFC",raw.replace("\r\n","\n").replace("\r","\n"))
        assert sha(text.encode())==r["canonical_text_sha256"]
        assert sha(" ".join(text.casefold().split()).encode())==r["group"]
        ids=tokenizer.encode(text,add_special_tokens=False).ids
        assert len(ids)==r["tokens"] and sha(wire_json(ids))==r["token_ids_sha256"]
        assert r["target_start_inclusive"]==1 and r["target_stop_exclusive"]==len(ids)
        for target in range(1,len(ids)):
            if nt:
                owner.update(b",")
            owner.update(wire_json([k,target]))
            nt+=1
    owner.update(b"]")
    assert owner.hexdigest()==roster["ordered_owner_keys_sha256"] and nt==roster["owned_targets"]
    result={"upstream":meta["url"],"upstream_sha256":raw_sha,"public_split":"train","physical_source_rows":len(rows),
            "eligible_articles_reconstructed":len(eligible),"selected_articles_reconstructed":len(ordered),
            "selected_exact_text_and_token_digests_reproduced":len(ordered),"owner_digest":owner.hexdigest(),
            "unique_targets":nt,"models":0,"protected_payloads_opened":0}
    assert not args.output.exists()
    args.output.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result))


if __name__=="__main__":
    main()
