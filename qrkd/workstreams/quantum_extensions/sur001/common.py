"""SUR-001 environment, bank membership and immutable fit products."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import psutil
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import surrogates as sur
from qrkd.feature_bank import TrajectoryBank,ids_digest,sha256

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
PROCESS=psutil.Process()
PROCESS.cpu_affinity([max(PROCESS.cpu_affinity())])
BANKS={"mnist":("BANK-001-B1-MNIST-20261122","88b2a1496257a80b5ab4ad84343c6e687130f4fddfc030eed981ac2a1d341c11"),
       "wiki":("BANK-001-B1-WIKITEXT-20261122-R2","a4eec6e394ff536adbda792145ac19ce12b23f4046cd5517d19027bf6c1365d1")}
TARGETS=(sur.EASY,sur.STRONG)
BASE=("DIRECT","STRUCT","ZERO")
FITTED=("RF32","NY","MLP-V","MLP-VG")
STAGES=("base","refresh")
ROLES=("student","teacher")


def utc():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def save(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,indent=1,allow_nan=False)
        f.write("\n")


def identity():
    return dict(code_commit=git("rev-parse","HEAD"),dirty=git("status","--porcelain"),utc=utc())


def bank(args,name):
    dirname,digest=BANKS[name]
    return TrajectoryBank(args.banks/dirname,expected_manifest_sha256=digest)


def partition(fit):
    groups=sorted({r["group_id"] for r in fit.rows},
                  key=lambda k:hashlib.sha256(("sur001-d1/"+k).encode()).digest())
    result=[]
    for branch,seed in ((0,17071),(1,17072)):
        allowed=set(groups[branch::2])
        rows=[i for i,r in enumerate(fit.rows) if r["group_id"] in allowed]
        draws=random.Random(seed).sample([(x,y) for j,x in enumerate(rows) for y in rows[j+1:]],128)
        landmarks=random.Random(seed+900).sample(rows,8)
        result.append((rows,draws,landmarks))
    return result


def fit_path(out,bank_name,target,role):
    return out/"fit"/f"{bank_name}-{target}-{role}"


def model(path,kind,stage,target):
    if kind in BASE:
        return sur.Surrogate(kind,target)
    state=torch.load(path/f"{kind}-{stage}.pt",weights_only=True)
    params={k:v for k,v in state.items() if not k.startswith("network.")}
    result=sur.Surrogate(kind,target,**params)
    result.load_state_dict(state)
    result.eval()
    return result


def reference_labels(raw,pairs,target):
    t=time.perf_counter()
    left,right=(sur.coordinates(raw[pairs[:,q]],target).detach().requires_grad_() for q in (0,1))
    adapt=time.perf_counter()-t
    oracle=sur.Surrogate("DIRECT",target)
    t=time.perf_counter()
    v=oracle(left,right)
    forward=time.perf_counter()-t
    t=time.perf_counter()
    dx,dy=torch.autograd.grad(v.sum(),(left,right))
    backward=time.perf_counter()-t
    return [v.detach(),dx.detach(),dy.detach()],dict(adapter_s=adapt,value_s=forward,vjp_s=backward,
        pair_values=len(v),pair_vjps=len(v),scalar_gradient_components=dx.numel()+dy.numel(),
        row_encoder_occurrences=2*len(v))


def fit_one(out,name,target,role,cell,parts):
    wall_start=time.perf_counter()
    path=fit_path(out,name,target,role)
    path.mkdir(parents=True,exist_ok=False)
    raw=torch.tensor(getattr(cell,role),dtype=torch.float64)
    receipt=dict(**identity(),bank=name,target=target,role=role,step=0,stages={})
    cum_pairs=[];cum_rows=[];cum_lm=[];labels=[]; mlps={}
    for kind in ("MLP-V","MLP-VG"):
        torch.manual_seed(27193)
        m=sur.Surrogate(kind,target)
        mlps[kind]=(m,torch.optim.Adam(m.parameters(),lr=.01),torch.Generator().manual_seed(8331))
    for s,(rows,draws,lm) in enumerate(parts):
        stage=STAGES[s]
        pairs=torch.tensor(draws)
        values,ledger=reference_labels(raw,pairs,target)
        labels.append(values)
        np.savez_compressed(path/f"targets-{stage}.npz",pairs=pairs.numpy(),
                            values=values[0].numpy(),grad_left=values[1].numpy(),grad_right=values[2].numpy())
        cum_rows+=rows;cum_lm+=lm;cum_pairs+=draws
        all_pairs=torch.tensor(cum_pairs)
        report=dict(available_step=0,physical_shared_label_acquisition=ledger,pair_ids=draws,
                    new_row_ids=[cell.keys[i] for i in rows],new_landmarks=[cell.keys[i] for i in lm],methods={})
        for kind in FITTED:
            start=time.perf_counter()
            info={}
            if kind=="RF32":
                m,width=sur.make_rf(target,sur.coordinates(raw[cum_rows],target))
                info.update(bandwidth=width,oracle_pair_values=0,oracle_pair_vjps=0)
            elif kind=="NY":
                m,ev=sur.make_nystrom(target,sur.coordinates(raw[cum_lm],target))
                info.update(landmarks=len(cum_lm),retained_rank=m.transform.shape[1],eigenvalues=ev.tolist(),
                            oracle_pair_values=len(cum_lm)**2,oracle_pair_vjps=0,logical_row_encodings=len(cum_lm))
            else:
                m,opt,rng=mlps[kind]
                left,right=(sur.coordinates(raw[all_pairs[:,q]],target) for q in (0,1))
                v,dx,dy=(torch.cat([pack[k] for pack in labels]) for k in range(3))
                trace=sur.fit_mlp(m,opt,rng,left,right,v,dx if kind=="MLP-VG" else None,
                                  dy if kind=="MLP-VG" else None,80 if s==0 else 40)
                info.update(trace=trace,oracle_pair_values=128,oracle_pair_vjps=128 if kind=="MLP-VG" else 0,
                            optimizer_steps=80 if s==0 else 40)
            elapsed=time.perf_counter()-start
            filename=path/f"{kind}-{stage}.pt"
            write_start=time.perf_counter()
            torch.save(m.state_dict(),filename)
            serialize=time.perf_counter()-write_start
            charge=ledger["adapter_s"]+ledger["value_s"] if kind.startswith("MLP") else 0.
            if kind=="MLP-VG":
                charge+=ledger["vjp_s"]
            info.update(fit_s_excluding_shared_labels=elapsed,serialization_s=serialize,standalone_new_cost_s=elapsed+charge+serialize,
                        state_file=filename.name,state_bytes=filename.stat().st_size,payload_bytes=sum(t.numel()*t.element_size() for t in m.state_dict().values()))
            report["methods"][kind]=info
        receipt["stages"][stage]=report
    receipt.update(fit_wall_seconds=time.perf_counter()-wall_start,logical_cpu=PROCESS.cpu_affinity(),torch_version=str(torch.__version__),numpy_version=np.__version__,python_version=sys.version,precision="float64/complex128",gpu_seconds=0,qpu_shots=0)
    save(path/"receipt.json",receipt)


def train(args):
    for name in BANKS:
        b=bank(args,name)
        cell=b.load("fit",0,purpose="fit")
        parts=partition(cell)
        for target in TARGETS:
            for role in ROLES:
                fit_one(args.out,name,target,role,cell,parts)
                print(name,target,role,"fit both stages",flush=True)
