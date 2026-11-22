"""Live YZ3 surrogate training and fixed-coordinate derivative checks for SUR-002."""
from collections import OrderedDict
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import comparative_relations, surrogates
from .vision_models import build_vision_model, VisionClassifier


def model_for(wide,seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if not wide:
            return build_vision_model("mnist","student")
        layers=[("conv1",nn.Conv2d(1,24,3,padding=1,bias=False)),("relu1",nn.ReLU()),
                ("conv2",nn.Conv2d(24,12,3,padding=1,bias=False)),("relu2",nn.ReLU()),
                ("pool",nn.MaxPool2d(2)),("down4",nn.AdaptiveAvgPool2d((4,4))),
                ("conv3",nn.Conv2d(12,12,1,bias=False)),("relu3",nn.ReLU())]
        return VisionClassifier(architecture_id="sur002_wide_mnist",input_shape=(1,28,28),
            grid_id="mnist_pool2_adaptive4_v1",trunk=nn.Sequential(OrderedDict(layers)),feature_shape=(12,4,4),hidden=16)


def image_view(images,shift):
    if not shift:
        return images
    return .7*F.pad(images[:,:,:,:-2],(2,0))


def frozen_map(arm,path=None):
    if arm in ("STRUCT","DIRECT"):
        return surrogates.Surrogate(arm,surrogates.STRONG).eval()
    kind={"NY8":"NY","NY16":"NY","MLPVG":"MLP-VG"}[arm]
    state=torch.load(path,weights_only=True,map_location="cpu")
    result=surrogates.Surrogate(kind,surrogates.STRONG,**{k:v for k,v in state.items() if not k.startswith("network.")})
    if kind=="MLP-VG":
        result=result.double()
    result.load_state_dict(state)
    return result.requires_grad_(False).eval()


def yz_pairs(raw,pairs,mapping):
    return mapping.from_rows(surrogates.coordinates(raw.double(),surrogates.STRONG),pairs)


def loss(student,teacher,indices,group_indices,arm,maps,loss_defs):
    if teacher.requires_grad or not student.requires_grad:
        raise ValueError("Expected detached teacher and connected student")
    if arm in ("TRIG","COS"):
        s=student.reshape(4,4,*student.shape[1:]).mean(1).flatten(1)
        t=teacher.reshape(4,4,*teacher.shape[1:]).mean(1).flatten(1)
        trial=SimpleNamespace(scale=1.,family="trig_r1" if arm=="TRIG" else "cosine")
        return comparative_relations.relation_term(s,t,group_indices,group_indices,trial,{},loss_defs,4)
    with torch.no_grad():
        t=yz_pairs(teacher,indices,maps["teacher"])
    s=yz_pairs(student,indices,maps["student"])
    return F.huber_loss(s,t,delta=1.)


def paired_jacobian(raw,pairs,mapping):
    left=raw[pairs[:,0]].detach().double().requires_grad_()
    right=raw[pairs[:,1]].detach().double().requires_grad_()
    a=surrogates.coordinates(left,surrogates.STRONG)
    b=surrogates.coordinates(right,surrogates.STRONG)
    k=mapping(a,b)
    gx,gy=torch.autograd.grad(k.sum(),(left,right))
    return k.detach(),torch.cat((gx.flatten(1),gy.flatten(1)),1)


def comparison(x,y):
    x=x.detach().double().flatten()
    y=y.detach().double().flatten()
    nx,ny=x.norm().item(),y.norm().item()
    delta=(x-y).norm().item()
    return {"norm":nx,"reference_norm":ny,"relative":delta/ny if ny>1e-14 else None,
            "cosine":(x@y).item()/(nx*ny) if min(nx,ny)>1e-14 else None,"l2":delta,"max_abs":(x-y).abs().max().item()}


def evaluate_maps(sraw,traw,pairs,maps):
    baseline=maps["STRUCT"]
    truth={role:paired_jacobian(raw,pairs,baseline[role]) for role,raw in (("student",sraw),("teacher",traw))}
    rows={}
    for name,models in maps.items():
        outputs={}
        record={}
        for role,raw in (("student",sraw),("teacher",traw)):
            k,g=truth[role] if name=="STRUCT" else paired_jacobian(raw,pairs,models[role])
            ke,ge=truth[role]
            error=(k-ke).abs()
            gradient=comparison(g,ge)
            signed=torch.linspace(-.7,.9,len(g),dtype=g.dtype)
            signed_error=(signed[:,None]*(g-ge)).abs().max().item()
            if name=="DIRECT" and (error.max().item()>1e-10 or signed_error>1e-9):
                raise AssertionError("Independent exact gate and compiled YZ3 routes diverged")
            record[role]={"value_rmse":error.square().mean().sqrt().item(),"max_value":error.max().item(),
                          "p95_value":error.quantile(.95).item(),"gradient":gradient,"max_signed_endpoint_vjp_error":signed_error}
            outputs[role]=(k,g)
        def update(v):
            c=(v["student"][0]-v["teacher"][0]).clamp(-1,1)/len(pairs)
            return v["student"][1]*c[:,None]
        occurrence,exact_occurrence=update(outputs),update(truth)
        record["endpoint_huber_gradient"]=comparison(occurrence,exact_occurrence)
        def accumulate(value):
            endpoints=value.reshape(len(pairs),2,-1)
            joint=value.new_zeros((len(sraw),endpoints.shape[-1]))
            for j in (0,1):
                joint.index_add_(0,pairs[:,j],endpoints[:,j])
            return joint
        record["shared_row_huber_gradient"]=comparison(accumulate(occurrence),accumulate(exact_occurrence))
        record["pass_value_and_raw_gradients"]=all(record[r]["value_rmse"]<=.02 and
            record[r]["gradient"]["relative"] is not None and record[r]["gradient"]["relative"]<=.10 and
            record[r]["gradient"]["cosine"] is not None and record[r]["gradient"]["cosine"]>=.95 for r in ("student","teacher"))
        rows[name]=record
    return rows


def refit_map(raw):
    with torch.no_grad():
        coords=surrogates.coordinates(raw.double(),surrogates.STRONG)
        model,eigenvalues=surrogates.make_nystrom(surrogates.STRONG,coords)
    return model.requires_grad_(False).eval(),eigenvalues.tolist()
