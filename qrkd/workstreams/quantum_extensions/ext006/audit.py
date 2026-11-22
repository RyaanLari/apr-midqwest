"""Recompute EXT-006 source identities, held-out hit counts and reuse denominators."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(p):
    return json.loads(p.read_text())


def verify(out,source):
    cap=read(out/"capture.json")
    x=np.memmap(source/"data/vision/MNIST/raw/train-images-idx3-ubyte",dtype=np.uint8,mode="r",offset=16,shape=(60000,28,28))
    y=np.memmap(source/"data/vision/MNIST/raw/train-labels-idx1-ubyte",dtype=np.uint8,mode="r",offset=8,shape=(60000,))
    protected=read(source/"artifacts/train-001-t1-mnist-fixed/dataset.json")
    excluded={hashlib.sha256(x[i].tobytes()).hexdigest() for i in protected["train"]+protected["dev"]}
    bank=read(source/"artifacts/BANK-001-B1-MNIST-20261122/manifest.json")
    old_groups={v for part in bank["cohorts"].values() for v in part["group_hashes"]}
    groups=set();pixels=set();views=set()
    for tag,c in cap["cells"].items():
        for row in c["rows"]:
            i=row["idx"]
            original=np.asarray(x[i])
            shifted=original.copy()
            if tag.startswith("B"):
                shifted[:,2:]=original[:,:-2]
                shifted[:,:2]=0
            raw=hashlib.sha256(original.tobytes()).hexdigest();view=hashlib.sha256(shifted.tobytes()).hexdigest()
            assert (raw,view,int(y[i]))==(row["original"],row["view_sha256"],row["label"])
            assert row["group"] not in groups and raw not in pixels|excluded and view not in views|excluded
            assert hashlib.sha256(row["group"].encode()).hexdigest() not in old_groups
            groups.add(row["group"]);pixels.add(raw);views.add(view)
        for k,entry in c["caches"].items():
            assert hashlib.sha256((out/entry["file"]).read_bytes()).hexdigest()==entry["sha256"]
            assert entry["distinct_pairs"]==256 and entry["online_max_abs"]<=1e-10
    assert len(groups)==1280
    reuse=read(out/"reuse.json")
    assert len(reuse["comparisons"])==12
    fits=[read(f) for f in (out/"fits").glob("*.json")]
    assert len(fits)==52 and all(not f["dirty"] for f in fits)
    seen={}
    for f in fits:
        for domain in ("A","B"):
            z=f["final_eval"][domain]
            assert z["gold"]==[r["label"] for r in cap["cells"][domain+"-eval"]["rows"]]
            assert sum(v==w for v,w in zip(z["gold"],z["predictions"]))==z["hits"]
        if not f["replay"]:
            seen.setdefault((f["domain"],f["arch"],f["seed"]),set()).add((f["initial_sha256"],f["schedule_sha256"]))
    assert len(seen)==12 and all(len(v)==1 for v in seen.values())
    for domain,count in (("A",9),("B",3)):
        record=reuse["frontiers"][domain]
        assert record["actual_cache_fits"]==count
        assert record["actual_cache_hits"]==record["actual_online_scalar_evaluations"]==count*1024
    print("Verified 1280 original/transformed hashes, 52 student fits, 104 evaluation vectors, 12 paired initializations, both reuse counts.")


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
