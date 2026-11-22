"""Independent interval-overlap check of global peak and grouped policy formulas."""
import argparse
from pathlib import Path
import json
import psutil

import numpy as np
from liveness import build,git_json,simulate


if __name__=="__main__":
    psutil.Process().cpu_affinity([2])
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--census-dir",type=Path,required=True)
    ap.add_argument("--directory",type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args()
    j=json.loads((args.directory/"lifetime.json").read_bytes())
    S=json.loads((args.directory/"corpus_sizes.json").read_bytes())
    cfg=git_json("configs/experiments/rep002_language_l1.json")
    tapes,sizes=build(cfg,args.census_dir,S)
    size=np.array(sizes,dtype=np.int64)
    all_jobs=[(seed,c) for seed in cfg["paired_seeds"] for arm in cfg["arm_order"] if arm!="ft" for c in cfg["corpus_order"]]
    flat=np.concatenate([np.frombuffer(tapes[key],dtype=np.uint32) for key in all_jobs])
    assert len(flat)==2700950
    base=np.arange(len(flat),dtype=np.int64)
    first=np.full(len(size),len(flat),dtype=np.int64)
    last=np.zeros(len(size),dtype=np.int64)
    np.minimum.at(first,flat,base)
    np.maximum.at(last,flat,base)
    delta=np.zeros(len(flat)+1,dtype=np.int64)
    np.add.at(delta,first,size)
    np.add.at(delta,last+1,-size)
    assert delta.sum()==0
    P=j["policies"]
    assert int(np.cumsum(delta).max())==P["original_global_last_use"]["peak_padded_positions"]
    single={k:int(size[np.unique(t)].sum()) for k,t in tapes.items()}
    # Every teacher-using arm in a seed revisits each cell before its final arm.
    assert max(sum(v for (s,_),v in single.items() if s==seed) for seed in cfg["paired_seeds"])==P["original_regenerate_each_seed"]["peak_padded_positions"]
    assert max(single.values())==P["hypothetical_regroup_methods_by_seed_corpus"]["peak_padded_positions"]
    assert int(size.max())==P["original_stream_every_batch"]["peak_padded_positions"]
    print("PASS. Independent first/last interval sweep and three analytical occupancy identities.")
