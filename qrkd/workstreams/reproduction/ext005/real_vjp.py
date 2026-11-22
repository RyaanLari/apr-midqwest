"""Independent analytic and finite-difference weight derivatives on actual BANK-001 fit rows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from qrkd.cached_teacher_relation import TargetCache, TargetContext, cached_rbf_loss, QUANTUM_TARGET
from qrkd.feature_bank import TrajectoryBank


def main():
    p=argparse.ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("pilot",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    measurements=json.loads((a.pilot/"measurements.json").read_bytes())
    bank=TrajectoryBank(a.bank,expected_manifest_sha256=measurements["bank_sha256"])
    cell=bank.load("fit",0,purpose="fit")
    meta=measurements["fit_cache"][QUANTUM_TARGET]
    ctx=TargetContext(**meta["context"])
    cache=TargetCache.load(a.pilot/meta["file"],sha256=meta["sha256"],context=ctx)
    # The first three registered pairs each occur in both directions plus a repeat.
    ids=cell.endpoint_pairs()[:3]
    occurrences=tuple(ids)+tuple((b,a) for a,b in ids)+(ids[0],)
    selected=sorted({k for pair in ids for k in pair})
    all_keys=list(cell.keys)
    x=np.array(cell.vectors("flatten_chw_C")[0][[all_keys.index(k) for k in selected]],dtype=np.float64)
    rng=np.random.default_rng(99473)
    w=rng.normal(size=(192,32))/np.sqrt(192)
    direction=rng.normal(size=w.shape)
    direction/=np.linalg.norm(direction)
    def calc(weights, derivative=False):
        z=np.tanh(x@weights)
        grad_z=np.zeros_like(z)
        losses=[]
        for a,b in occurrences:
            i,j=selected.index(a),selected.index(b)
            delta=z[i]-z[j]
            k=np.exp(-np.dot(delta,delta)/32)
            y=cache.entries[tuple(sorted((a,b)))]
            residual=k-y
            losses.append(residual**2/2 if abs(residual)<=1 else abs(residual)-.5)
            g=(-2/32/len(occurrences))*np.clip(residual,-1,1)*k*delta
            grad_z[i]+=g
            grad_z[j]-=g
        return x.T@(grad_z*(1-z**2)) if derivative else np.mean(losses)
    manual=calc(w,True)
    aweight=torch.tensor(w,requires_grad=True)
    z=torch.tanh(torch.tensor(x)@aweight)
    loss=cached_rbf_loss(z,selected,occurrences,cache,context=ctx)
    actual=torch.autograd.grad(loss,aweight)[0].numpy()
    assert np.max(np.abs(actual-manual))<1e-12 and np.linalg.norm(actual)>1e-7
    reference=float(np.sum(manual*direction))
    fds=[float((calc(w+h*direction)-calc(w-h*direction))/(2*h)) for h in (1e-3,1e-4,1e-5)]
    assert abs(reference)>1e-10
    assert max(abs(d-reference) for d in fds)<1e-10
    output={"cache_sha256":meta["sha256"],"selected_fit_keys":selected,"pair_occurrences":occurrences,
            "live_adapter_grad_norm":float(np.linalg.norm(actual)),"max_autograd_manual_error":float(np.abs(actual-manual).max()),
            "directional_derivative":reference,"centered_differences":fds,"steps":[1e-3,1e-4,1e-5],
            "manual_loss":float(calc(w)),"torch_loss":float(loss.detach())}
    with a.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(output,f,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
