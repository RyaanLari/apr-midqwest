"""Freeze no-score W2-LU1 article ownership from the published validation transport."""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["RAYON_NUM_THREADS"]="1"
import psutil
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RULE="ad7130449f3609ba40058d5197e0de27c037b756"
M1="3719c1d61fd13009a53454e98c65ee8caaffc2b8"
SOURCE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
sha=lambda b:hashlib.sha256(b).hexdigest()
def serialize(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
def canonical(t):
    return unicodedata.normalize("NFC",t.replace("\r\n","\n").replace("\r","\n"))
def content(t):
    return sha(" ".join(canonical(t).casefold().split()).encode())
def dump(path,x):
    path.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+"\n").encode())
def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    psutil.Process().cpu_affinity([6]);stamp=time.perf_counter()
    a=args.canonical/"artifacts"
    released=a/"proto001-wikitext-articles-v2"
    orig=a/"spec002-language-sources-20261122T045645Z"
    checked={}
    def verify(path,h=None):
        data=path.read_bytes()
        if h is not None:assert sha(data)==h,path.name
        checked[path.relative_to(a).as_posix()]=sha(data)
        return data
    def blob(commit,file):
        b=subprocess.check_output(["git","show",commit+":"+file],cwd=ROOT)
        checked[commit+":"+file]=sha(b)
        return b
    assert b"28 eligible whole-article groups" in blob(RULE,"workstreams/reviewer/language_efficiency/W2_LU1_DECISION.md")
    assert b'"validation"' in blob(SOURCE,"src/qrkd/comparative_language.py")
    m1=json.loads(blob(M1,"workstreams/reviewer/milestone1/input_reference.json"))
    refdir="research/evidence/custody/v2/wikitext2/"
    manifest=json.loads(blob("b4bf9f9446c6237e94d0503807261fa61942be0b",refdir+"manifest.json"))
    ns=manifest["namespace"]
    acq=json.loads(verify(orig/"retrieval.json"))
    parquet=orig/"raw/wikitext2-dev.parquet"
    evidence=acq["wikitext2-dev.parquet"]
    assert evidence["accepted"] and evidence["http_status"]==200
    assert evidence["url"].endswith("/wikitext-2-raw-v1/validation-00000-of-00001.parquet")
    verify(parquet,evidence["sha256"])
    assert evidence["sha256"]==ns["sources"]["wikitext2-dev.parquet"]
    card=verify(orig/"raw/wikitext2-card.md",acq["wikitext2-card.md"]["sha256"]).decode()
    assert "- cc-by-sa-3.0" in card and "- gfdl" in card and "CC BY-SA 4.0" in card
    keyfile=released/"wikitext2.selected.json"
    selected=json.loads(verify(keyfile,ns["files"][keyfile.name]))
    reg_file=released/"wikitext2.rows.jsonl.gz"
    reg=[json.loads(x) for x in gzip.decompress(verify(reg_file,ns["files"][reg_file.name])).splitlines()]
    fullfile=released/"wikitext2-full-dev.jsonl"
    verify(fullfile,manifest["partitions"]["dev"]["full_corpus"]["sha256"])
    public=rows(fullfile)
    raw_lines=pq.read_table(parquet,columns=["text"],use_threads=False).column(0).to_pylist()
    cuts=[]
    for idx,line in enumerate(raw_lines):
        title=line.strip()
        if re.fullmatch(r"=\s+[^=\r\n].*?\s+=",title) and (idx==0 or not raw_lines[idx-1].strip()) and idx+1<len(raw_lines) and not raw_lines[idx+1].strip():
            cuts.append(idx)
    assert len(cuts)==len(public)==60 and not any(s.strip() for s in raw_lines[:cuts[0]])
    for r,lo,hi in zip(public,cuts,cuts[1:]+[len(raw_lines)]):
        reconstructed="".join(v if v.endswith("\n") else v+"\n" for v in raw_lines[lo:hi])
        assert reconstructed==r["text"] and r["document_id"]==f"wikitext2:dev:row{lo+1}" and r["split"]=="validation"
        assert content(reconstructed)==r["source_group"]
    def get_selected(side):
        f=released/f"wikitext2.{side}.jsonl"
        verify(f,ns["files"][f.name])
        rr=rows(f)
        assert [q["document_id"] for q in rr]==selected[side]
        assert all(r["source_group"]==content(r["text"]) and r["split"]==("validation" if side=="dev" else "train") for r in rr)
        return rr
    cap=get_selected("dev");fit=get_selected("train")
    assert len(cap)==32 and len(fit)==256
    # Bound to the actual M1 token-ownership reference, not merely the cap size.
    m1counts=m1["dev_document_token_counts"]
    capids={r["document_id"] for r in cap}
    assert capids==set(m1counts)
    assert {r["document_id"]:r for r in public if r["document_id"] in capids}=={r["document_id"]:r for r in cap}
    subset=sorted([r for r in public if r["document_id"] not in capids],key=lambda r:r["document_id"])
    assert len(subset)==28
    tokfile=orig/"prepared/gpt2-tokenizer/tokenizer.json"
    verify(tokfile,acq["tokenizer.json"]["sha256"])
    tok=Tokenizer.from_file(str(tokfile))
    tokenized={r["document_id"]:tok.encode(canonical(r["text"]),add_special_tokens=False).ids for r in public}
    for doc,count in m1counts.items():
        assert len(tokenized[doc])-1==count
    def ids(rr):return {r["document_id"] for r in rr}
    candidate=ids(subset); group={r["source_group"] for r in subset}
    canon_hash={sha(canonical(r["text"]).encode()) for r in subset}
    assert candidate.isdisjoint(ids(fit)|capids) and len(group)==28 and len(canon_hash)==28
    regby={r["id"]:r for r in reg}
    titlekeys={v for doc in candidate for v in regby[doc]["provenance"]}
    compare={}
    for lane,rr in [("m1_dev32",cap),("fit256",fit)]:
        check={"ids":len(candidate&ids(rr)),"groups":len(group&{r["source_group"] for r in rr}),
            "canonical_text":len(canon_hash&{sha(canonical(r["text"]).encode()) for r in rr}),
            "folded_normalized_text":len(group&{content(r["text"]) for r in rr}),
            "title_provenance":len(titlekeys&{v for r in rr for v in regby[r["document_id"]]["provenance"]})}
        assert not any(check.values())
        compare[lane]=check
    for lane in ("rep","core","extension","transfer","train"):
        metadata=[r for r in reg if r["lane"]==lane]
        overlap={"ids":len(candidate&{r["id"] for r in metadata}),"groups":len(group&{r["component"] for r in metadata}),
                 "folded_normalized_text":len(group&{r["content"] for r in metadata}),
                 "title_provenance":len(titlekeys&{v for r in metadata for v in r["provenance"]})}
        assert not any(overlap.values())
        compare["registry_"+lane]={"rows":len(metadata),**overlap}
    assert all(regby[r["document_id"]]["lane"]=="dev" and regby[r["document_id"]]["content"]==r["source_group"] and
               regby[r["document_id"]]["component"]==r["source_group"] for r in subset)
    def owners(sequence):
        return [(r["document_id"],j) for r in sequence for j in range(1,len(tokenized[r["document_id"]]))]
    assert sha(serialize(owners(cap)))==m1["development_owners_sha256"]
    owned=owners(subset)
    all_owned=sum(len(v)-1 for v in tokenized.values())
    assert len(owned)==len(set(owned))==all_owned-m1["development_targets"]
    archive=[{"document_id":r["document_id"],"source_group":r["source_group"],"canonical_sha256":sha(canonical(r["text"]).encode()),
       "tokens":len(tokenized[r["document_id"]]),"token_ids_sha256":sha(serialize(tokenized[r["document_id"]])),"owned_targets":len(tokenized[r["document_id"]])-1} for r in subset]
    ordered_native_bytes=b"".join((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in subset)
    bankfile=released/"bank-prefix-audit.json"
    bank=json.loads(verify(bankfile,manifest["bank_audit_sha256"]))
    seen={}
    for cohort,meta in bank["cohorts"].items():
        parents={x["parent"] for x in meta["items"]}
        seen[cohort]=sorted(candidate&parents)
    # Existing accepted no-score span census. All lookups below are hashed row metadata and index intervals.
    span=a/"transfer-overlap-t1-20261122"
    old=json.loads((ROOT/"workstreams/tensor_networks/transfer_overlap/raw_inventory.json").read_bytes())["files"]
    def indexlines(n):
        return [json.loads(line) for line in gzip.decompress(verify(span/n,old[n]["sha256"])).splitlines()]
    idx=indexlines("document-index.jsonl.gz")
    spans={}
    for width in (32,64):
        rr=indexlines(f"matches-{width}.jsonl.gz")
        for which in ("p1_fit","full_fit"):
            strikes=set()
            for row in rr:
                if any(idx[i]["lane"]=="wikitext2.train" and (which=="full_fit" or idx[i]["p1_physical"]) for i,_ in row["occ"]):
                    for i,s in row["occ"]:
                        doc=idx[i]
                        if doc["lane"]=="wikitext2.dev" and doc["source_group"] in group:
                            strikes.update((doc["source_group"],j) for j in range(s+1,s+width))
            spans[f"{width}/{which}"]={"predictable_interior_targets":len(strikes),"recipient_articles":len({g for g,j in strikes})}
    args.out.mkdir(exist_ok=True,parents=True)
    result={"study":"W2-LU1 training/development-only pre-score custody","rule_commit":RULE,"execution_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
      "huggingface_source":evidence["url"],"dataset_card_source":acq["wikitext2-card.md"]["url"],"dataset_card_sha256":acq["wikitext2-card.md"]["sha256"],
      "record_order":"lexical document_id, then ascending zero-based absolute target index from 1","full_validation_articles":len(public),
      "full_validation_transport_rows":len(raw_lines),"full_validation_owned":all_owned,"old_m1_owned":m1["development_targets"],
      "candidate_articles":len(subset),"candidate_token_count":sum(r["tokens"] for r in archive),"candidate_owned":len(owned),
      "ordered_ids_sha256":sha(serialize([r["document_id"] for r in subset])),"ordered_owner_keys_sha256":sha(serialize(owned)),
      "ordered_corpus_jsonl_sha256_if_native_serialized":sha(ordered_native_bytes),"file_sha256":checked,"intersections":compare,
      "bank_parent_intersections":seen,"prior_span_census":spans,"score_calls":0,"protected_payloads_opened":0,"cases":archive,
      "wall_seconds":time.perf_counter()-stamp}
    dump(args.out/"sealed.json",result)
    print("sealed",len(subset),len(owned),result["ordered_owner_keys_sha256"],str(seen),spans)


if __name__=="__main__":
    main()
