"""Replay distinct BANK-001 validation pairs using a dense whole-state Schmidt projection."""
import os
import sys
from pathlib import Path
import json
import math
import hashlib
import time
import subprocess
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import psutil
psutil.Process().cpu_affinity([2])
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd.feature_bank import TrajectoryBank
from qrkd import truncated_mps as tn
from atlas import wire_angles
torch.set_num_threads(1)

def scalar(a,b,kind,mode,cap):
    def state(x):
        x=x.reshape(32,-1).mean(1) if kind=="wikitext" else x.flatten()
        angles=x.reshape(-1,4).sum(0)
        rot=np.ones((1,1))
        for w in angles:
            c,s=np.cos(w/2),np.sin(w/2)
            rot=np.kron(rot,[[c,-s],[s,c]])
        v=rot[:,0].copy()
        gate=np.eye(4)[[0,1,3,2]]
        for i in range(3):
            v=np.kron(np.eye(2**i),np.kron(gate,np.eye(2**(2-i)))) @ v
            if cap==1:
                m=v.reshape(2**(i+1),-1)
                u,s,vh=np.linalg.svd(m,full_matrices=False)
                v=np.outer(u[:,0],vh[0]).ravel()
        return rot@v if mode=="f2" else v
    l,r=state(a),state(b)
    if mode=="f2":
        return np.dot(l,r)**2
    l,r=l.reshape(2,-1),r.reshape(2,-1)
    return np.sum((l@l.T)*(r@r.T))

def main(canon,raw):
    m=json.loads((ROOT/"research/evidence/BANK-001-B1.json").read_bytes())
    out=[]
    for tag,cap in zip(("mnist","wikitext"),m["captures"]):
        bank=TrajectoryBank(canon/cap["canonical_relative"],expected_manifest_sha256=cap["manifest_sha256"])
        step=bank.steps[1]
        c=bank.load("validation",step,purpose="validate")
        occurrence=9
        p=c.pairs[occurrence]
        x,t=[np.array(q[p],dtype=float).reshape(2,-1) for q in (c.student,c.teacher)]
        rng=np.random.default_rng(124)
        d=rng.normal(size=x.shape)
        d/=np.linalg.norm(d)
        for mode in ("f2","p1"):
            by={}
            for bond in (1,2):
                xn=torch.from_numpy(x.copy()).requires_grad_()
                spec=tn.KernelSpec(4,1 if mode=="p1" else 2,"first_wire_hs" if mode=="p1" else "fidelity")
                try:
                    scalar_live=tn.pair_values(wire_angles(xn,tag,4),torch.tensor([[0,1]]),spec,tn.TruncationSpec(bond)).values[0]
                    gradient,=torch.autograd.grad(scalar_live,xn)
                except tn.UnsupportedTruncationGradient as guard:
                    by[bond]={"guard":guard.event}
                    continue
                target=float(scalar(t[0],t[1],tag,mode,bond))
                k=float(scalar(x[0],x[1],tag,mode,bond))
                def loss(z):
                    residual=scalar(z[0],z[1],tag,mode,bond)-target
                    return (residual**2)/2 if abs(residual)<=1 else abs(residual)-.5
                h=1e-5
                fd=(loss(x+h*d)-loss(x-h*d))/(2*h)
                expected_direction=float((gradient.numpy()*d).sum()*np.clip(k-target,-1,1))
                assert abs(fd-expected_direction)<2e-7,(tag,mode,bond,fd,expected_direction)
                assert abs(scalar_live.item()-k)<5e-11
                by[bond]={"k":k,"t":target,"grad":gradient.numpy(),"direction":expected_direction,"fd":fd}
            file=raw/"cells"/f"{tag}-validation-student-{step:03}-{mode}.json"
            observation=json.loads(file.read_bytes())
            e=by[2]
            t0=e["t"]
            g0=e["grad"]*np.clip(e["k"]-t0,-1,1)
            for bond,ans in by.items():
                row=observation["caps"][str(bond)]["rows"][occurrence]
                if "guard" in ans:
                    assert not row["gradient_supported"]
                    out.append({"domain":tag,"mode":mode,"cap":bond,"guard":ans["guard"]})
                    continue
                et=float(np.linalg.norm(ans["grad"]*np.clip(ans["k"]-t0,-1,1)-g0))
                at=float(np.linalg.norm(ans["grad"]*np.clip(ans["k"]-ans["t"],-1,1)-g0))
                assert abs(row["loss_g_exacttarget"]-et)<1e-9 and abs(row["loss_g_approxtarget"]-at)<1e-9
                out.append({"domain":tag,"mode":mode,"cap":bond,"validation_step":step,"occurrence":occurrence,
                            "keys":observation["endpoint_keys"][occurrence],"dense_k":ans["k"],"dense_t":ans["t"],
                            "abs_archived_kernel_error":abs(row["k"]-ans["k"]),"actual_directional_huber_fd":ans["fd"],
                            "abs_directional_huber_discrepancy":abs(ans["direction"]-ans["fd"]),
                            "abs_exact_target_vector_check":abs(row["loss_g_exacttarget"]-et),
                            "abs_approx_target_vector_check":abs(row["loss_g_approxtarget"]-at)})
    return out

if __name__=="__main__":
    canon,raw,out=map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter()
    result={"id":"APX-001-A1-HUBER-R1","code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"status":"running"}
    try:
        result["checks"]=main(canon,raw)
        result["status"]="passed"
    finally:
        result["wall_s"]=time.perf_counter()-begin
        (out/"huber.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
        print(result["status"],result.get("checks",[]).__len__())
