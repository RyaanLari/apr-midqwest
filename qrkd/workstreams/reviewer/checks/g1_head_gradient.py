"""Independent full-vocabulary CE, forward KL, masking and checkpointed tile audit."""
import ast
import hashlib
import json
import os
import subprocess
import types
import warnings

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ref="9660a41cac2d20f52644ad9b5f25bb76dd68e963"
path="workstreams/experiments/eval001_gpu/probe.py"
code=subprocess.check_output(["git","show",ref+":"+path])
tree=ast.parse(code)
definitions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="head_losses"]
assert len(definitions)==1
space={"torch":torch,"F":F,"TEMPERATURE":2.}
exec(compile(ast.Module(body=definitions,type_ignores=[]),path,"exec"),space)
actual=space["head_losses"]
rng=np.random.default_rng(5565)
vocab=101
sw=rng.normal(0,0.5,(vocab,7)).astype("float32")
tw=rng.normal(0,0.6,(vocab,5)).astype("float32")
sh=rng.normal(0,0.7,(3,4,7)).astype("float32")
th=rng.normal(0,0.9,(3,4,5)).astype("float32")
labels=np.array([[0,31,0,54],[0,16,42,0],[21,37,13,70]],dtype="int64")
mask=np.array([[True,False,True,True],[False,True,False,False],[False]*4])
weight=0.5
T=2.


def probabilities(x):
    centered=x-x.max(axis=1,keepdims=True)
    logp=centered-np.log(np.exp(centered).sum(axis=1,keepdims=True))
    return np.exp(logp),logp


def oracle(h,t,labels):
    # Evaluate with binary64 intermediates using the exact supplied real32 features.
    h,t,ws,wt=[x.astype("float64") for x in (h,t,sw,tw)]
    logits,reference=h@ws.T,t@wt.T
    p,logp=probabilities(logits)
    z,logz=probabilities(logits/T)
    q,logq=probabilities(reference/T)
    ce=-logp[np.arange(len(h)),labels].mean()
    kd=T*T*(q*(logq-logz)).sum(1).mean()
    p[np.arange(len(h)),labels]-=1
    dlogit=(p+weight*T*(z-q))/len(h)
    return ce,kd,dlogit.T@h,dlogit@ws


def run(name,active):
    y=labels[active]
    h=sh[active]
    t=th[active]
    ce_ref,kd_ref,dw,dh=oracle(h,t,y)
    errs=[]
    for tile in (1,3,17):
        s=torch.nn.Linear(7,vocab,bias=False)
        teacher=torch.nn.Linear(5,vocab,bias=False)
        with torch.no_grad():
            s.weight.copy_(torch.tensor(sw))
            teacher.weight.copy_(torch.tensor(tw))
        sm=types.SimpleNamespace(lm_head=s)
        tm=types.SimpleNamespace(lm_head=teacher)
        x=torch.tensor(h,requires_grad=True)
        u=torch.tensor(t,requires_grad=True)
        lab=torch.tensor(y)
        ce,kd=0.,0.
        def chunk(x,u,l):
            return actual(sm,tm,x,u,l)
        for start in range(0,len(lab),tile):
            rows=slice(start,start+tile)
            a,b=checkpoint(chunk,x[rows],u[rows],lab[rows],use_reentrant=False,preserve_rng_state=False)
            ce,kd=ce+a,kd+b
        objective=(ce+weight*kd)/len(y)
        objective.backward()
        assert teacher.weight.grad is None and u.grad is None
        de=max(abs(ce.item()/len(y)-ce_ref),abs(kd.item()/len(y)-kd_ref))
        grad_gap=max(abs(s.weight.grad.numpy()-dw).max(),abs(x.grad.numpy()-dh).max())
        errs.append((de,float(grad_gap)))
        assert de<2e-6 and grad_gap<2e-7
    return {"valid_tokens":len(y),"active_label_zero":int((y==0).sum()),"mean_ce":ce_ref,"mean_kd":kd_ref,
            "max_mean_ce_or_kd_error":max(z[0] for z in errs),"max_weight_or_hidden_vjp_error":max(z[1] for z in errs)}


with warnings.catch_warnings(record=True):
    all_rows=run("all",np.ones_like(mask))
    active=run("masked",mask)
    ignored_labels=torch.tensor(np.where(mask,labels,-100).reshape(-1))
    s=types.SimpleNamespace(lm_head=lambda x:x@torch.tensor(sw.T))
    t=types.SimpleNamespace(lm_head=lambda x:x@torch.tensor(tw.T))
    ce,kd=actual(s,t,torch.tensor(sh.reshape(-1,7)),torch.tensor(th.reshape(-1,5)),ignored_labels)
    assert abs(ce.item()/mask.sum()-active["mean_ce"])<2e-6
    assert abs(kd.item()/mask.sum()-active["mean_kd"])>0.1
    assert abs(ce.item()/mask.size-active["mean_ce"])>0.1
print(json.dumps({"source":ref,"source_sha256":hashlib.sha256(code).hexdigest(),"torch":torch.__version__,"device":"CPU",
                  "vocabulary":vocab,"temperature":T,"tile_sizes":[1,3,17],"all":all_rows,"masked":active,
                  "kd_ignore_index_only_divided_by_valid_count":kd.item()/int(mask.sum()),
                  "ce_ignore_index_divided_by_physical_slots":ce.item()/mask.size},indent=2))
