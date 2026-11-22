"""Exact local Hilbert–Schmidt kernel for an open Ry–CNOT staircase."""
from functools import lru_cache
import torch
from torch.nn import functional as F

EPSILON=1e-12
WEIGHT=.025


def angles(raw):
    if raw.ndim<2 or raw.shape[-1] not in (384,768) or not raw.is_floating_point():
        raise ValueError("Expected original student or teacher final hidden rows")
    working=raw if raw.dtype==torch.float64 else raw.float()
    bins=working.reshape(*working.shape[:-1],32,working.shape[-1]//32).mean(dim=-1)
    return F.normalize(bins,p=2,dim=-1,eps=EPSILON).reshape(*bins.shape[:-1],8,4).sum(dim=-2)


def bloch_xz(theta,entangled=True):
    s=theta.sin()
    c=theta.cos()
    if entangled:
        s=torch.cat((s[...,:-1]*s[...,1:],s[...,-1:]),dim=-1)
        c=c.cumprod(dim=-1)
    # The real state has Y=0 on every wire.
    return torch.stack((s,c),dim=-1)


def _packed_scores(b,pairs):
    left=b.index_select(-3,pairs[:,0])
    right=b.index_select(-3,pairs[:,1])
    return .5*(1+(left*right).sum(dim=(-1,-2))/b.shape[-2])


def exact_scores(raw,pairs,entangled=True):
    with torch.autocast(device_type=raw.device.type,enabled=False):
        return _packed_scores(bloch_xz(angles(raw),entangled=entangled),pairs)


@lru_cache(maxsize=None)
def _inverse_cnot_staircase(width,device):
    # The chronological forward map takes input labels to output labels.
    target=torch.arange(1<<width,device=device)
    for wire in range(width-1):
        target=target^(((target>>wire)&1)<<(wire+1))
    return torch.argsort(target)


def dense_states(theta,entangled=True):
    """Explicit 2**n amplitudes with little-endian wires and exact gates."""
    amp=theta.new_ones((*theta.shape[:-1],1))
    c,s=(.5*theta).cos(),(.5*theta).sin()
    for cq,sq in zip(c.unbind(-1),s.unbind(-1),strict=True):
        amp=torch.cat((amp*cq[...,None],amp*sq[...,None]),dim=-1)
    if entangled:
        idx=_inverse_cnot_staircase(theta.shape[-1],theta.device)
        amp=amp.index_select(-1,idx)
    return amp


def dense_marginals(amp,width):
    density=[]
    for wire in range(width):
        factors=amp.reshape(*amp.shape[:-1],1<<(width-wire-1),2,1<<wire)
        factors=factors.transpose(-3,-2).flatten(-2)
        density.append(factors@factors.transpose(-1,-2))
    return torch.stack(density,dim=-3)


def dense_scores(raw,pairs,entangled=True):
    with torch.autocast(device_type=raw.device.type,enabled=False):
        theta=angles(raw)
        rho=dense_marginals(dense_states(theta,entangled=entangled),theta.shape[-1])
        lhs=rho.index_select(-4,pairs[:,0])
        rhs=rho.index_select(-4,pairs[:,1])
        # Reduced real density matrices are symmetric, hence Frobenius vs trace agree.
        return (lhs*rhs).sum(dim=(-1,-2)).mean(dim=-1)


def loss_with_scores(student,teacher,pairs,score=exact_scores):
    """One native Huber term per independent B1 with detached role-specific targets."""
    s=score(student,pairs)
    with torch.no_grad():
        t=score(teacher.detach(),pairs)
    raw=F.huber_loss(s,t,reduction="none",delta=1.).mean(dim=-1)
    return WEIGHT*raw,s,t
