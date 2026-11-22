"""Five active predictions drawn from padded and overlapping real trainer windows."""
from pathlib import Path
import json
import os
import subprocess
import sys
import types
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ref="5d63b1d6af802a445e7c4c54f36e1988239398ed"
pkg=types.ModuleType("reviewlt")
pkg.__path__=[]
sys.modules[pkg.__name__]=pkg
for name in ("numerics","dense","baselines","features","language_eval","language_training"):
    code=subprocess.check_output(["git","show",f"{ref}:src/qrkd/{name}.py"])
    mod=types.ModuleType(pkg.__name__+"."+name)
    mod.__file__=str(Path("src/qrkd")/(name+".py"))
    sys.modules[mod.__name__]=mod
    exec(compile(code,name+".py","exec"),mod.__dict__)
    setattr(pkg,name,mod)
lt=pkg.language_training
windows=[lt.Window("a",0,0,1,(3,0,4,0)),lt.Window("a",0,1,4,(0,4,0,7)),lt.Window("b",0,0,1,(5,0))]
loc=[(0,0,0),(0,1,4),(0,2,0),(1,2,7),(2,0,0)]
ids,att,owned=lt.collate(windows,0,torch.device("cpu"))
assert [tuple(row) for row in owned.nonzero().tolist()]==[(i,j) for i,j,_ in loc]
assert [ids[i,j+1].item() for i,j,_ in loc]==[y for _,_,y in loc]
rng=np.random.default_rng(147)
sw=rng.normal(size=(19,4))
tw=rng.normal(size=(19,5))
s=rng.normal(size=(3,4,4))
t=rng.normal(size=(3,4,5))
selected=np.array([s[i,j] for i,j,y in loc])
tt=np.array([t[i,j] for i,j,y in loc])
labels=np.array([y for i,j,y in loc])
errors=[]
def logs(z):
    z=z-z.max(axis=1,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1,keepdims=True))
for temp in (.75,2.,3.25):
    z=selected@sw.T
    logp=logs(z)
    pst=logs(z/temp)
    qt=logs((tt@tw.T)/temp)
    ce=-logp[np.arange(len(labels)),labels].sum()
    kl=(np.exp(qt)*(qt-pst)).sum()*temp**2
    dlog=np.exp(logp)-np.eye(19)[labels]+.37*temp*(np.exp(pst)-np.exp(qt))
    expected_grad=np.zeros_like(s)
    for (i,j,_),d in zip(loc,dlog):
        expected_grad[i,j]=d@sw
    for tile in (1,3,17):
        head=torch.nn.Linear(4,19,bias=False).double()
        teacher=torch.nn.Linear(5,19,bias=False).double()
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(sw))
            teacher.weight.copy_(torch.from_numpy(tw))
        model=types.SimpleNamespace(lm_head=head)
        fixed=types.SimpleNamespace(lm_head=teacher)
        hs=torch.tensor(s,requires_grad=True)
        ht=torch.tensor(t,requires_grad=True)
        c,k=lt.tiled_token_sums(model,fixed,hs,ht,ids,owned,tile=tile,temperature=temp,kd=True)
        (c+.37*k).backward()
        assert teacher.weight.grad is None and ht.grad is None
        errors.append(max(abs(c.item()-ce),abs(k.item()-kl),np.max(abs(hs.grad.numpy()-expected_grad)),
                          np.max(abs(head.weight.grad.numpy()-dlog.T@selected))))
assert max(errors)<1e-12
print(json.dumps({"source":ref,"valid":len(loc),"logical_slots":owned.numel(),"owned_label0":int((labels==0).sum()),
                  "temperatures":[.75,2,3.25],"tiles":[1,3,17],"max_ce_kl_hidden_or_head_error":max(errors)},indent=2))
