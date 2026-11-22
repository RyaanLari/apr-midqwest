"""Measure conditional first-batch gradient signal and bias on the replayed training states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from replay import snap
from witness import ideal


def run(out,canonical):
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    snapshot=out/"real-start-source"; snapshot.mkdir(exist_ok=True)
    mod=snap(snapshot); apx=mod.apx_workloads()
    from qrkd import physical_sampling as physics, sampled_training as sampled
    rows=[]
    for domain,cls,grid in (("mnist",apx.Vision,(64,1024,16384,65536,262144)),("wikitext",apx.Language,(64,1024,4096,16384,65536))):
        work=cls(canonical,snapshot);net,_=work.initialize(104759)
        entries,meta=work.schedule(104759)
        _,raw,s,t,p,_=work.batch(net,entries[0])
        positions,inv=torch.unique(p.reshape(-1),sorted=True,return_inverse=True)
        angles=sampled.grouped_angles(s[positions])
        a=angles.detach().numpy(); b=sampled.grouped_angles(t[positions]).detach().numpy()
        compact=inv.reshape(-1,2).numpy()
        loss,g=ideal(a,b,compact)
        tape=physics.make_tape(a,b,compact,"first_wire_hs",1)
        exact_native=torch.autograd.grad(angles,raw,grad_outputs=torch.tensor(g),retain_graph=True)[0].detach().numpy()
        saved=torch.load(out/f"{domain}-exact-first.pt",map_location="cpu",weights_only=True)["native"].numpy()
        parity=float(abs(exact_native-saved).max())
        if parity>2e-7:raise ArithmeticError((domain,parity))
        xnorm=np.linalg.norm(g)
        for law in ("physical","gaussian"):
            for q in grid:
                draws=[];losses=[]
                for rep in range(256):
                    seeds=[sampled.make_seed("SHOT002-review",domain,104759,law,q,rep,role) for role in ("s","t")]
                    v,_,_,_=sampled.measure(tape,q=q,gaussian=law=="gaussian",
                        student_seed=seeds[0],teacher_seed=seeds[1],key=("repeat",),source_angles=a)
                    draws.append(v.gradient.flatten());losses.append(v.loss)
                z=np.asarray(draws); flat=g.flatten();mean=z.mean(0)
                var=z.var(axis=0,ddof=1).sum()
                norms=np.linalg.norm(z,axis=1)
                cosine=z@flat/(norms*xnorm)
                rows.append(dict(domain=domain,law=law,q=q,seed=104759,replicates=len(z),tape=meta["hash"],
                    exact_angle_grad_norm=float(xnorm),native_vs_dense_max_error=parity,
                    empirical_l2_snr=float(xnorm/np.sqrt(var)),relative_gradient_mean_shift=float(np.linalg.norm(mean-flat)/xnorm),
                    relative_gradient_rmse=float(np.sqrt(np.mean(np.sum((z-flat)**2,axis=1)))/xnorm),
                    mean_cosine=float(cosine.mean()),nonpositive_direction_fraction=float(np.mean(cosine<=0)),
                    mean_loss=float(np.mean(losses)),exact_loss=float(loss),loss_mc_se=float(np.std(losses,ddof=1)/16)))
        del net,work
    (out/"real-start-resolution.json").write_bytes((json.dumps(rows,sort_keys=True,separators=(",",":"))+"\n").encode())
    print("verified real starting states:",len(rows),"conditional cells",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--canonical",type=Path,required=True);a=p.parse_args()
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",USE_TF="0",USE_FLAX="0",HF_HUB_OFFLINE="1")
    import psutil
    psutil.Process().cpu_affinity([0]);run(a.out,a.canonical)
