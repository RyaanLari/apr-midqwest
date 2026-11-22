"""Validate the summed evidence and serialize portable content-free findings."""
import argparse
import csv
import json
from pathlib import Path

import psutil
from inputs import NAMES, digest, dump
from target_union import lines


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    psutil.Process().cpu_affinity([6])
    read=lambda x:json.loads(x.read_bytes())
    sources=read(a.raw/"sources.json")
    direct=read(a.raw/"independent-bytes.json")
    maximal=read(a.raw/"maximal.json")
    portable=read(a.out/"w2_p1_dev_ranges.json")
    trace=read(a.out/"eval001_g2_trace.json")
    docs=lines(a.raw/"document-index.jsonl.gz")
    assert all(v==0 for v in sources["denominators"]["whole_normalized_cross_lane_digest_counts"].values())
    assert direct["all_pairs_and_all_positions_agree"]
    details={}
    for l in (32,64):
        data=read(a.raw/f"matrix-{l}.json")
        hit=lines(a.raw/f"matches-{l}.jsonl.gz")
        assert len(hit)==data["multiple_lane_verified_keys"]
        assert len(direct["results"][str(l)]["all_15_pairs"])==15
        assert len(direct["results"][str(l)]["exact_decoded_byte_digests"])==len(hit)
        full=[r for r in data["directions"] if not r["recipient_p1"] and not r["donor_p1"]]
        assert len(full)==30
        assert all(r["unique_span_keys"]==0 for r in full if r["recipient"].split(".")[0]!=r["donor"].split(".")[0])
        w=[r for r in data["directions"] if r["recipient"]=="wikitext2.dev" and r["donor"]=="wikitext2.train" and r["recipient_p1"]]
        for r in w:
            key=f"{l}/"+("p1_fit" if r["donor_p1"] else "full_fit")
            for field,count in (("owned_ranges","unique_targets"),("completion_ranges","unique_completions")):
                assert sum(y-x for d in portable["documents"] for x,y in d["exposures"][key][field])==r[count]
        assert sum(sum(y-x for x,y in d["matches"][str(l)]["affected_owned_ranges"]) for d in trace["documents"])==0
        compact={}
        for k,v in maximal[str(l)].items():
            if v["longest_tokens"]:
                compact[k]={n:w for n,w in v.items() if n!="rows"}
        details[str(l)]={"enumerated":data["screen"]["all_windows"],"verified_sequences":len(hit),
             "all_cross_corpus_pairs":12,"positive_cross_corpus_pairs":0,"maximal":compact,
             "within_domain":[r for r in data["directions"] if r["recipient"].endswith(".dev") and
                         r["donor"].endswith(".train") and r["recipient"].split(".")[0]==r["donor"].split(".")[0]]}
    with (a.out/"target_union.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==108
    for r in rows:
        l=r["tokens"]
        matched=next(v for v in details[l]["within_domain"] if v["recipient"]==r["recipient"] and
            str(v["recipient_p1"])==r["recipient_p1"] and str(v["donor_p1"])==r["donor_p1"])
        expect=0 if r["donors"]=="other_corpora" else matched["unique_targets"]
        assert int(r["unique_targets"])==expect
    inventory={f.relative_to(a.raw).as_posix():{"bytes":f.stat().st_size,"sha256":digest(f.read_bytes())}
                   for f in sorted(a.raw.rglob("*")) if f.is_file()}
    dump(a.out/"raw_inventory.json",{"raw_root":a.raw.name,"files":inventory,"count":len(inventory),
         "bytes":sum(v["bytes"] for v in inventory.values())})
    dump(a.out/"observed.json",{"task":"PROTO-001/SPEC-002 train/development overlap T1","status":"producer_verified_pending_native_independent_review",
       "primary":read(a.raw/"finished.json"),"exhaustive_second_algorithm":{k:direct[k] for k in ("pid","start_utc","completed_utc","wall_s","peak_bytes","all_pairs_and_all_positions_agree")},
       "denominators":sources["denominators"],"input_sha256":sources["input_sha256"],"resolutions":details,
       "eval001_g2_trace_sha256":digest((a.out/"eval001_g2_trace.json").read_bytes()),
       "w2_p1_ranges_sha256":digest((a.out/"w2_p1_dev_ranges.json").read_bytes()),
       "target_union_csv_sha256":digest((a.out/"target_union.csv").read_bytes()),
       "raw_inventory_sha256":digest((a.out/"raw_inventory.json").read_bytes())})
    print("verified raw files",len(inventory),"bytes",sum(v["bytes"] for v in inventory.values()),flush=True)


if __name__=="__main__":
    main()
