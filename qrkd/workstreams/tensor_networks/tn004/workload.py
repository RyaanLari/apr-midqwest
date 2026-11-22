"""Shared deterministic workload; no cached states or transfers between calls."""
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import analytic,dense,mps

CFG=json.loads((ROOT/"research/protocols/TN-004-v1.json").read_text())
BACKENDS={"analytic":analytic,"dense":dense,"mps":mps}
KERNELS={"f1":("fidelity",1),"f2":("fidelity",2),"p1":("first_wire_hs",1)}


def workload(n):
    rng=random.Random(CFG["seed"]+n)
    x=torch.tensor([[rng.uniform(-.9,.9) for _ in range(2*n)] for _ in range(CFG["bank_rows"])],dtype=torch.float64)
    pairs=torch.tensor(CFG["pairs"],dtype=torch.long)
    weights=x.new_tensor(CFG["cotangents"])
    direction=x.new_tensor([[rng.uniform(-1,1) for _ in row] for row in x])
    return x,pairs,weights,direction


def signature(x,p,c):
    return {k:hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
            for k,t in [("feature_le_f64",x),("ordered_pairs_le_i64",p),("cotangents_le_f64",c)]}


def specification(n,mode):
    m,r=KERNELS[mode]
    cls=dense.KernelSpec if n<=CFG["dense_limit"] else mps.KernelSpec
    return cls(n,r,m)
