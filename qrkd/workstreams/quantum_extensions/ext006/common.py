"""EXT-006 input identities, typed target-cache contexts and differentiable training models."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import analytic
from qrkd.cached_teacher_relation import CLASSICAL_TARGET,QUANTUM_TARGET,TargetCache,TargetContext,generate_targets,rbf_pairs
from qrkd.feature_bank import sha256
from qrkd.training import model_digest
from qrkd.vision_models import build_vision_model

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
process=psutil.Process()
process.cpu_affinity([max(process.cpu_affinity())])
SEEDS=(13001,13007,13013)
ARCH={"W":([12,16],32),"N":([4,8],8),"D":([6],8)}
ARMS=("kd","classical","cache","online")
DOMAINS=("A","B")
VIEWS={"A":"unit-scale-v1","B":"translate-right2-zero-fill/unit-scale-v1"}
FILES={"train-images-idx3-ubyte":"ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
       "train-labels-idx1-ubyte":"65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5"}
BANK_SHA="88b2a1496257a80b5ab4ad84343c6e687130f4fddfc030eed981ac2a1d341c11"
CAN=Path(r"C:\Users\Ryaan\Desktop\qrkd")
ADAPTER="flatten_C192_then_32_contiguous_means_of_six_float64_v1"


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def canonical(o):
    return json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()


def digest(o):
    return hashlib.sha256(canonical(o)).hexdigest()


def tdigest(a):
    return hashlib.sha256(a.detach().contiguous().numpy().tobytes()).hexdigest()


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf-8",newline="\n") as handle:
        json.dump(obj,handle,indent=1,allow_nan=False)
        handle.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def timed(fn):
    start=time.perf_counter()
    val=fn()
    return val,time.perf_counter()-start


def timing(fn,count=5):
    samples=[timed(fn)[1] for _ in range(count+1)]
    return dict(first_s=samples[0],median_warm_s=statistics.median(samples[1:]),warm_samples_s=samples[1:])


def teacher(args):
    p=args.source/"artifacts/train-001-t1-mnist-fixed/teacher.pt"
    meta=read(ROOT/"research/evidence/retained/train-001-t1-mnist-fixed.json")["files"]
    assert sha256(p)==meta["teacher.pt"]["sha256"]
    cp=torch.load(p,map_location="cpu",weights_only=True)
    t=build_vision_model("mnist","teacher").eval().requires_grad_(False)
    t.load_state_dict(cp["state"])
    assert model_digest(t)==cp["fingerprint"]
    return t,dict(checkpoint_sha256=meta["teacher.pt"]["sha256"],tensor_sha256=model_digest(t))


def image_bytes(a,domain):
    if domain=="A":
        return np.array(a,copy=True)
    shifted=np.zeros_like(a)
    shifted[...,2:]=a[...,:-2]
    return shifted


def sources(args):
    raw=args.source/"data/vision/MNIST/raw"
    for f,h in FILES.items():
        assert sha256(raw/f)==h
    images=np.memmap(raw/"train-images-idx3-ubyte",mode="r",dtype=np.uint8,offset=16,shape=(60000,28,28))
    ys=np.memmap(raw/"train-labels-idx1-ubyte",mode="r",dtype=np.uint8,offset=8,shape=(60000,))
    inv=args.source/"artifacts/train-001-t1-mnist-fixed/dataset.json"
    assert sha256(inv)==read(ROOT/"research/evidence/retained/train-001-t1-mnist-fixed.json")["files"]["dataset.json"]["sha256"]
    old=read(inv)
    blocked=set(old["train"])|set(old["dev"])
    bank=args.source/"artifacts/BANK-001-B1-MNIST-20261122/manifest.json"
    assert sha256(bank)==BANK_SHA
    group_hashes={h for c in read(bank)["cohorts"].values() for h in c["group_hashes"]}
    bank_rows=[i for i in range(len(ys)) if hashlib.sha256(f"mnist/train/{i:05d}".encode()).hexdigest() in group_hashes]
    assert len(bank_rows)==len(group_hashes)
    blocked.update(bank_rows)
    seen={hashlib.sha256(images[i].tobytes()).hexdigest() for i in blocked}
    eligible=sorted((i for i in range(len(ys)) if i not in blocked),
                    key=lambda i:hashlib.sha256(f"qrkd-ext006-r1/{i}".encode()).digest())
    pointer=0;result={}
    for domain in DOMAINS:
        for cohort,count in (("fit",256),("eval",384)):
            rows=[];views=[]
            while len(rows)<count:
                i=eligible[pointer];pointer+=1
                pixel=hashlib.sha256(images[i].tobytes()).hexdigest()
                arr=image_bytes(images[i],domain)
                view=hashlib.sha256(arr.tobytes()).hexdigest()
                if pixel in seen or view in seen:
                    continue
                seen.update((pixel,view))
                rows.append(dict(key=f"mnist/train/{i:05d}/{VIEWS[domain]}",group=f"mnist/train/{i:05d}",idx=i,
                                 original=pixel,view_sha256=view,label=int(ys[i])))
                views.append(arr)
            result[domain,cohort]=dict(rows=rows,x=torch.tensor(np.stack(views)).float().unsqueeze(1)/255,
                                       y=torch.tensor([r["label"] for r in rows]),domain=domain,cohort=cohort)
    return result,dict(excluded_prior_count=len(blocked),prior_bank_count=len(bank_rows),prior_teacher_data_count=len(set(old["train"])|set(old["dev"])),
                       eligible_indices_inspected=pointer,source_group_counts={d+":"+c:len(v["rows"]) for (d,c),v in result.items()})


def adapter(z):
    return z.flatten(1).to(torch.float64).reshape(len(z),32,6).mean(2)


@torch.no_grad()
def encode(t,x):
    logits=[];native=[]
    for i in range(0,len(x),32):
        q,h=t.forward_features(x[i:i+32])
        logits.append(q);native.append(h)
    return torch.cat(logits),torch.cat(native)


def context(rows,h,teacher_id,domain,cohort,*,preprocessing=ADAPTER,kind=QUANTUM_TARGET):
    if len(rows)!=len(h) or len({r["key"] for r in rows})!=len(rows):
        raise ValueError("Mismatched or duplicate semantic row")
    payload=sorted((r["key"],r["original"],r["view_sha256"],tdigest(z)) for r,z in zip(rows,h))
    return TargetContext(digest([FILES,payload]),teacher_id,cohort,VIEWS[domain],"trunk.relu3",preprocessing,kind)


def pairs_template():
    result=[]
    for block in range(8):
        local=random.Random(2991+block).sample([(i,j) for i in range(32) for j in range(i+1,32)],32)
        result.extend((32*block+i,32*block+j) for i,j in local)
    return torch.tensor(result)


def sem(rows,p):
    return [(rows[i]["key"],rows[j]["key"]) for i,j in p.tolist()]


@torch.no_grad()
def online(features,p):
    return analytic.pair_values(features,p,analytic.KernelSpec(4,2,"fidelity")).values


class Student(nn.Module):
    def __init__(self,arch):
        super().__init__()
        widths,dim=ARCH[arch]
        blocks=[];incoming=1
        for channels in widths:
            blocks.extend((nn.Conv2d(incoming,channels,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)))
            incoming=channels
        self.trunk=nn.Sequential(*blocks,nn.AdaptiveAvgPool2d((3,3)))
        self.embedding=nn.Linear(incoming*9,dim)
        self.readout=nn.Linear(dim,10)

    def forward(self,x):
        z=self.embedding(self.trunk(x).flatten(1)).tanh()
        return self.readout(z),z


def parser():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("prepare","train","analyze"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path,default=CAN)
    return p
