"""Verify the archived step-99 REP state through the first resumed epoch."""
from itertools import permutations, product
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["OMP_NUM_THREADS"]="1"
import torch

from first_block import digest, read


def check(before,after,trial):
    old=torch.load(before,map_location="cpu",weights_only=True)
    new=torch.load(after,map_location="cpu",weights_only=True)
    if old["identity"]!=new["identity"] or old["initial_fingerprint"]!=new["initial_fingerprint"]:
        raise ValueError("Registered checkpoint identity changed on restoration.")
    cfg=read(trial/"resolved_config.json")
    data=read(trial/"dataset.json")
    ids=data["split"]["train"]
    width=cfg["batch_size"]
    start,end=old["step"],new["step"]
    if (start,end)!=(99,len(ids)//width):
        raise ValueError("Scout expects the retained step-99 to first-epoch checkpoint.")
    a,b=old["batch_order"],new["batch_order"]
    if a["epoch"]!=1 or b["epoch"]!=1 or a["cursor"]!=start*width or b["cursor"]!=end*width:
        raise ValueError("Resumed first epoch changed its existing training cursor.")
    if not torch.equal(a["order"],b["order"]) or not torch.equal(a["generator"],b["generator"]):
        raise ValueError("First epoch permutation or saved generator changed.")
    rng=random.Random()
    rng.setstate(old["rng"]["pairs"])
    q=cfg["sampling"]
    rows=width//q["group_size"]
    tuples=(list(product(range(rows),repeat=2)),list(permutations(range(width),2)),list(permutations(range(width),3)))
    names=("quantum","distance","angle")
    quotas=(q["quantum_pairs"],q["rkd_pairs"],q["rkd_triplets"])
    state=bytes.fromhex(old["draw_digest"])
    for k in range(start,end):
        selected=[ids[i] for i in a["order"][k*width:(k+1)*width].tolist()]
        draw={name:[items[j] for j in rng.sample(range(len(items)),n)]
              for name,items,n in zip(names,tuples,quotas,strict=True)}
        wire=json.dumps({"step":k+1,"ids":selected,"draw":draw},sort_keys=True,separators=(",",":"),allow_nan=False)
        state=hashlib.sha256(state+hashlib.sha256(wire.encode()).digest()).digest()
    if state.hex()!=new["draw_digest"] or rng.getstate()!=new["rng"]["pairs"]:
        raise ValueError("Draw stream did not continue from the archived checkpoint.")
    steps=lambda x:sorted(int(v["step"]) for v in x["optimizer"]["state"].values())
    sa,sb=steps(old),steps(new)
    if not sa or len(sa)!=len(sb) or any(a!=start or b!=end for a,b in zip(sa,sb,strict=True)):
        raise ValueError("Adam step counters did not continue.")
    return {"old_step":start,"new_step":end,"old_sha256":digest(before),"new_sha256":digest(after),
            "initial":old["initial_fingerprint"],"config_sha256":old["identity"]["config_sha256"],
            "old_draw":old["draw_digest"],"new_draw":new["draw_digest"],"checked_draws":end-start,
            "adam_state_entries":len(sa),"same_registered_identity":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("before","after","trial","output"):
        p.add_argument(f"--{key}",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    result=check(a.before,a.after,a.trial)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
