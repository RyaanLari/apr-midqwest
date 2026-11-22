"""Independently evaluate seven TRAIN-001 loss functions at real MNIST weights."""
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ref="96e641bdcb97dd0c756e15ec3da39b72352d180e"
root=Path(sys.argv[1])
raw=root/"MNIST/raw"
packet=Path(sys.argv[2])
pkg=types.ModuleType("reviewtrain")
pkg.__path__=[]
sys.modules[pkg.__name__]=pkg
for name in ("numerics","dense","baselines","features","language_eval","training","vision_models"):
    source=subprocess.check_output(["git","show",f"{ref}:src/qrkd/{name}.py"])
    target=types.ModuleType(pkg.__name__+"."+name)
    sys.modules[target.__name__]=target
    exec(compile(source,name+".py","exec"),target.__dict__)
    setattr(pkg,name,target)

controls=json.loads((packet/"controls.json").read_bytes())
config=json.loads((packet/"resolved_config.json").read_bytes())
image_file=raw/"train-images-idx3-ubyte"
label_file=raw/"train-labels-idx1-ubyte"
ids=controls["fixed_batch_ids"]
image=np.memmap(image_file,dtype=np.uint8,offset=16,mode="r",shape=(60000,1,28,28))[ids]
labels=np.memmap(label_file,dtype=np.uint8,offset=8,mode="r",shape=(60000,))[ids].astype(np.int64)
x=torch.tensor(image).double()/255
y=torch.tensor(labels)
s=pkg.vision_models.build_vision_model("mnist","student").double().eval()
t=pkg.vision_models.build_vision_model("mnist","teacher").double().eval()
s.load_state_dict(torch.load(packet/"student_000000.pt",map_location="cpu",weights_only=False)["model"])
t.load_state_dict(torch.load(packet/"teacher.pt",map_location="cpu",weights_only=False)["state"])
t.requires_grad_(False)
draw=pkg.training.Draw(**{k:tuple(map(tuple,v)) for k,v in controls["draw"].items()})
opts=pkg.training.Relations(kernel=pkg.dense.KernelSpec(**config["kernel"]),temperature=config["temperature"],
                            huber_delta=config["huber_delta"],**config["sampling"])
with torch.no_grad():
    tl,th=t.forward_features(x)
tl,th=tl.numpy(),th.numpy()


def kernel(h,name):
    # The four adjacent images are averaged over the sample axis. Flatten
    # CHW in logical order, then compute four interleaved raw-coordinate sums.
    g=h.reshape(4,4,-1).mean(axis=1)
    angles=g.reshape(4,-1,4).sum(1)
    states=[]
    for row in angles:
        v=np.zeros(16)
        v[0]=1
        for _ in range(2 if name=="fidelity_r2" else 1):
            for q,z in enumerate(row):
                lo=np.array([i for i in range(16) if not i&(1<<q)])
                hi=lo+(1<<q)
                c=np.cos(z/2)
                r=np.sin(z/2)
                a,b=v[lo],v[hi]
                v[lo],v[hi]=c*a-r*b,r*a+c*b
            for q in range(3):
                lo=np.array([i for i in range(16) if (i>>q)&3==1])
                hi=lo+(2<<q)
                v[lo],v[hi]=v[hi],v[lo]
        states.append(v)
    if name=="projected_r1":
        rows=[v.reshape(-1,2).T@v.reshape(-1,2) for v in states]
        return np.array([np.trace(rows[i]@rows[j]) for i,j in draw.quantum])
    return np.array([np.dot(states[i],states[j])**2 for i,j in draw.quantum])


def logp(z):
    z=z-z.max(axis=1,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1,keepdims=True))


def scalar(name):
    with torch.no_grad():
        logits,h=s.forward_features(x)
    logits,h=logits.numpy(),h.numpy()
    if name=="task": return -logp(logits)[np.arange(len(y)),labels].mean()
    if name=="output_kd":
        lp=logp(tl/2)
        return 4*np.mean((np.exp(lp)*(lp-logp(logits/2))).sum(axis=1))
    if name=="rkd_distance":
        def distances(bank):
            g=bank.reshape(len(bank),-1)
            a=np.array([np.linalg.norm(g[i]-g[j]) for i,j in draw.distance])
            return a/a.mean()
        res=distances(h)-distances(th)
    elif name=="rkd_angle":
        def cosines(bank):
            g=bank.reshape(len(bank),-1)
            u=np.array([g[i]-g[j] for i,j,k in draw.angle])
            v=np.array([g[k]-g[j] for i,j,k in draw.angle])
            return (u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
        res=cosines(h)-cosines(th)
    else:
        res=kernel(h,name)-kernel(th,name)
    return np.where(abs(res)<=1,res*res/2,abs(res)-0.5).mean()


results={}
p=s.trunk.conv3.weight
for name in ("task","output_kd","rkd_distance","rkd_angle","fidelity_r1","fidelity_r2","projected_r1"):
    is_k=name in ("fidelity_r1","fidelity_r2","projected_r1")
    term="relation" if is_k else name
    spec=pkg.dense.KernelSpec(4,2 if name=="fidelity_r2" else 1,"first_wire_hs" if name=="projected_r1" else "fidelity")
    _,terms,meta=pkg.training.vision_terms(s,t,x,y,ids,dataset="mnist",grid_id=s.grid_id,
                                          options=replace(opts,kernel=spec),draw=draw,coefficients={term:1})
    loss=terms[term]
    grad,=torch.autograd.grad(loss,p)
    index=int(torch.argmax(abs(grad.flatten())))
    value=scalar(name)
    old=float(p.flatten()[index].detach())
    h=1e-6
    with torch.no_grad(): p.flatten()[index]=old+h
    hi=scalar(name)
    with torch.no_grad(): p.flatten()[index]=old-h
    lo=scalar(name)
    with torch.no_grad(): p.flatten()[index]=old
    fd=(hi-lo)/(2*h)
    actual=float(grad.flatten()[index])
    gap=abs(fd-actual)
    assert abs(value-loss.item())<1e-11 and abs(actual)>1e-7 and gap<2e-7, (name,value,loss,fd,actual)
    assert all(v.grad is None for v in t.parameters())
    results[name]={"scalar_gap":abs(value-loss.item()),"conv3_coordinate":index,"autograd":actual,
                   "finite_difference":fd,"grad_gap":gap}
print(json.dumps({"producer":ref,"checkpoint_folder":packet.name,
                  "student0_sha256":hashlib.sha256((packet/"student_000000.pt").read_bytes()).hexdigest(),
                  "teacher_sha256":hashlib.sha256((packet/"teacher.pt").read_bytes()).hexdigest(),"methods":results},indent=2))
