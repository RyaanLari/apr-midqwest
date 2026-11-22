"""Fixed four-wire SUR-001 maps. All live student computations preserve raw derivatives."""
import math

import torch
from torch import nn

from . import extension_screen as ext

EASY="S01-F1"
STRONG="EXT-YZ3-F-v1"


def coordinates(raw, target):
    if target==STRONG:
        return ext.angles(raw,4,"row_major")
    if target!=EASY:
        raise ValueError(target)
    if raw.ndim==4:
        v=raw.flatten(1)
    elif raw.ndim==2 and raw.shape[1]%32==0:
        v=raw.reshape(len(raw),32,-1).mean(2)
    else:
        raise ValueError("Expected raw aligned image or whole-token hidden vector")
    return v.reshape(len(raw),-1,4).sum(1)


def gate_state(a,target):
    method={"reps":1 if target==EASY else 3,"axes":"YY" if target==EASY else "YZ","edges":"open"}
    return ext.states(torch.cat((a,torch.zeros_like(a)),1) if target==EASY else a,method)


def compiled_yz3(a):
    gates=ext.single(*a.chunk(2,1),"YZ")
    layer=gates[:,0]
    for q in range(1,4):
        layer=torch.einsum("bij,bkl->bikjl",gates[:,q],layer).reshape(len(a),2**(q+1),2**(q+1))
    basis=torch.arange(16,device=a.device)
    inverse=(basis^(basis<<1)) & 15
    state=layer[:,:,0]
    for _ in range(2):
        state=(layer @ state[:,inverse,None]).squeeze(-1)
    return state


class Surrogate(nn.Module):
    def __init__(self, kind, target, **payload):
        super().__init__()
        self.kind=kind
        self.target=target
        d=4 if target==EASY else 8
        if kind in ("MLP-V","MLP-VG"):
            self.network=nn.Sequential(nn.Linear(2*d,24),nn.Tanh(),nn.Linear(24,12))
        for key,value in payload.items():
            self.register_buffer(key,value.detach())

    def row(self,a):
        if self.kind=="DIRECT":
            return gate_state(a,self.target)
        if self.kind=="STRUCT":
            return a if self.target==EASY else compiled_yz3(a)
        if self.kind=="ZERO":
            return torch.ones_like(a[:,:1])+a[:,:1]*0
        if self.kind=="RF32":
            phase=a @ self.freq.T
            return torch.cat((phase.cos(),phase.sin()),1)/math.sqrt(len(self.freq))
        if self.kind=="NY":
            exact=Surrogate("STRUCT",self.target)
            value=exact.row(a)
            return exact.cross(value,self.landmark_states) @ self.transform
        if self.kind in ("MLP-V","MLP-VG"):
            vector=self.network(torch.cat((a.sin(),a.cos()),1))
            return torch.nn.functional.normalize(vector,dim=1,eps=1e-14)
        raise ValueError(self.kind)

    def paired(self,l,r):
        if self.kind=="STRUCT" and self.target==EASY:
            return torch.cos((l-r)/2).square().prod(1)
        if self.kind=="DIRECT" or (self.kind=="STRUCT" and self.target==STRONG):
            return (l.conj()*r).sum(1).abs().square()
        dot=(l*r).sum(1)
        return dot.square() if self.kind in ("MLP-V","MLP-VG") else dot

    def cross(self,l,r):
        if self.kind=="STRUCT" and self.target==EASY:
            return torch.cos((l[:,None,:]-r[None,:,:])/2).square().prod(2)
        if self.kind=="DIRECT" or (self.kind=="STRUCT" and self.target==STRONG):
            return (l.conj() @ r.T).abs().square()
        dot=l @ r.T
        return dot.square() if self.kind in ("MLP-V","MLP-VG") else dot

    def forward(self,a,b):
        return self.paired(self.row(a),self.row(b))

    def from_rows(self,a,pairs):
        emb=self.row(a)
        return self.paired(emb[pairs[:,0]],emb[pairs[:,1]])


def make_rf(target,coordinates_fit):
    rng=torch.Generator().manual_seed(3187)
    width=coordinates_fit.shape[1]
    if target==EASY:
        u=torch.rand(32,width,generator=rng,dtype=coordinates_fit.dtype)
        freq=(u<.25).to(u)-(u>.75).to(u)
        bandwidth=None
    else:
        distance=torch.pdist(coordinates_fit)
        positive=distance[distance>0]
        if len(positive)==0:
            raise ValueError("Undefined positive fit bandwidth")
        bandwidth=float(positive.quantile(.5))
        freq=torch.randn(32,width,generator=rng,dtype=coordinates_fit.dtype)/bandwidth
    return Surrogate("RF32",target,freq=freq),bandwidth


def make_nystrom(target,landmarks):
    exact=Surrogate("STRUCT",target)
    states=exact.row(landmarks)
    gram=exact.cross(states,states)
    eig,V=torch.linalg.eigh(gram)
    keep=eig>1e-8
    transform=V[:,keep]/eig[keep].sqrt()
    return Surrogate("NY",target,landmark_states=states,transform=transform),eig.detach()


def endpoint_values_grads(model,left,right,*,create_graph=False):
    x=left.detach().requires_grad_(True)
    y=right.detach().requires_grad_(True)
    v=model(x,y)
    gx,gy=torch.autograd.grad(v.sum(),(x,y),create_graph=create_graph)
    return v,gx,gy


def fit_mlp(model,optimizer,batch_rng,x,y,labels,gx,gy,steps):
    gscale=torch.cat((gx,gy),1).square().mean().clamp_min(1e-12) if model.kind=="MLP-VG" else None
    trace=[]
    for step in range(steps):
        index=torch.randint(len(labels),(64,),generator=batch_rng)
        if model.kind=="MLP-VG":
            pred,px,py=endpoint_values_grads(model,x[index],y[index],create_graph=True)
            derivative=((px-gx[index]).square().mean()+(py-gy[index]).square().mean())/2
        else:
            pred=model(x[index],y[index])
            derivative=None
        value=(pred-labels[index]).square().mean()
        loss=value if derivative is None else value+.1*derivative/gscale
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0,steps-1):
            trace.append({"iteration":step+1,"value_mse":float(value.detach()),
                          "grad_mse":None if derivative is None else float(derivative.detach()),"loss":float(loss.detach())})
    return trace
