"""Replay exact REP-002 train schedules from train-only census identities and lengths."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess

import psutil


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def footprint(positions, entries):
    return {"keys":entries,"positions":positions,"fp32_payload_bytes":positions*768*4,
            "fp16_payload_bytes":positions*768*2}


def schedules(rows, plans):
    lengths = {r["id"]:r["tokens"] for r in rows if r["id"]==r["representative"]}
    representatives = sorted(lengths)
    # Window semantics are a function of immutable train bytes, tokenizer, row ID and span.
    # Include the first owned offset. Epoch itself changes loss provenance, not teacher input.
    windows = {}
    independent = 0
    for doc,n in lengths.items():
        ws = []
        for j in range(math.ceil(max(0,n-1)/511)):
            end = min(n,512+j*511)
            start = max(0,end-512)
            ws.append((doc,start,end,1+j*511))
            independent += end-start
        windows[doc] = ws
    union = {}
    per_seed = []
    for plan in plans:
        seed = plan["seed"]
        pending = []
        keys = {}
        h = hashlib.sha256()
        padded = 0
        updates = 0
        own = 0
        cnt = 0
        def group(batch):
            identity = tuple(batch)
            width = max(e-s for _,s,e,_ in batch)
            return identity,len(batch)*width
        for epoch in range(3):
            names = representatives.copy()
            random.Random(f"language-order-v1/{seed}/{epoch}").shuffle(names)
            for doc in names:
                for w in windows[doc]:
                    h.update((json.dumps([epoch,*w],ensure_ascii=False,separators=(",",":"))+"\n").encode())
                    own += w[2]-w[3]
                    cnt += 1
                    pending.append(w)
                    if len(pending)==4:
                        k,p = group(pending)
                        keys[k] = p
                        padded += p
                        updates += 1
                        pending = []
        if pending:
            k,p = group(pending)
            keys[k] = p
            padded += p
            updates += 1
        assert (h.hexdigest(),updates,own,cnt)==(plan["order_sha256"],plan["steps"],plan["owned"],plan["windows"])
        per_seed.append({"seed":seed,"owned":own,"updates":updates,"windows":cnt,
                         "all_occurrences":footprint(padded,updates),
                         "unique_same_batch":footprint(sum(keys.values()),len(keys))})
        union.update(keys)
    return {"per_seed":per_seed,"unique_exact_batch_all_seeds_epochs":footprint(sum(union.values()),len(union)),
            "hypothetical_unique_unpadded_row":footprint(independent,sum(len(v) for v in windows.values())),
            "one_epoch_owned":sum(max(0,n-1) for n in lengths.values()),"distinct_documents":len(lengths)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--census-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    psutil.Process().cpu_affinity([2])
    dig = file_hash(args.census_dir/"census.json")
    assert dig=="15e2a2c15187e8ff1f137a0af53a05b8877901aec551e6cb76e0af6391bccde0"
    data = json.loads((args.census_dir/"census.json").read_bytes())
    result = {"census_sha256":dig,"train_aliases_sha256":{},"corpora":{}}
    for name,rec in data["datasets"].items():
        path = args.census_dir/(name+"-train-aliases.json")
        src = file_hash(path)
        assert src==rec["splits"]["train"]["ordered_alias_sha256"]
        result["train_aliases_sha256"][name] = src
        result["corpora"][name] = schedules(json.loads(path.read_bytes()),rec["plans"])
    result["observed_free_bytes"]=shutil.disk_usage(args.out.parent).free
    result["code"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    with args.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print("Verified 15 train-only schedule digests",flush=True)


if __name__=="__main__":
    main()
