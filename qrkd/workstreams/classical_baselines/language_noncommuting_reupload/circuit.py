"""Two-register exact fidelity for Ry, common CNOT staircase, data-dependent Rz."""
from functools import lru_cache

import torch
from torch.nn import functional as F

EPSILON=1e-12
SCALE=1.0
WEIGHT=.025


def normalized_bins(raw):
    if raw.ndim<2 or raw.shape[-1] not in (384,768) or not raw.is_floating_point():
        raise ValueError("Expected role-specific raw final-hidden coordinates")
    work=raw if raw.dtype==torch.float64 else raw.float()
    pooled=work.reshape(*work.shape[:-1],32,work.shape[-1]//32).mean(-1)
    return F.normalize(pooled,p=2,dim=-1,eps=EPSILON)*SCALE


def split_bins(z):
    groups=z.reshape(*z.shape[:-1],4,8)
    return groups[...,:4].sum(dim=-2),groups[...,4:].sum(dim=-2)


def _phase_and_weights(a,b,pairs):
    left,right=pairs.unbind(dim=-1)
    cc=(.5*a).cos()
    ss=(.5*a).sin()
    c=cc.index_select(-2,left)*cc.index_select(-2,right)
    s=ss.index_select(-2,left)*ss.index_select(-2,right)
    difference=.5*(b.index_select(-2,left)-b.index_select(-2,right))
    phase=torch.complex(difference.cos(),difference.sin())
    return c,s,phase


def _absolute_squared(z):
    return z.real.square()+z.imag.square()


def overlap_by_parity(a,b,pairs,entangled=True):
    c,s,phase=_phase_and_weights(a,b,pairs)
    if not entangled:
        return (c*phase+s*phase.conj()).prod(dim=-1)
    zero=torch.ones_like(phase[...,0])
    one=torch.zeros_like(zero)
    for cq,sq,pq in zip(c.unbind(-1),s.unbind(-1),phase.unbind(-1),strict=True):
        zero,one=(zero*cq+one*sq)*pq,(one*cq+zero*sq)*pq.conj()
    return zero+one


def paired_fidelity(raw,pairs,entangled=True):
    with torch.autocast(device_type=raw.device.type,enabled=False):
        a,b=split_bins(normalized_bins(raw))
        return _absolute_squared(overlap_by_parity(a,b,pairs,entangled=entangled))


def original_fidelity(raw,pairs):
    with torch.autocast(device_type=raw.device.type,enabled=False):
        z=normalized_bins(raw)
        i,j=pairs.unbind(dim=-1)
        diff=z.index_select(-2,i)-z.index_select(-2,j)
        theta=diff.reshape(*diff.shape[:-1],8,4).sum(dim=-2)
        return (.5*theta).cos().square().prod(dim=-1)


@lru_cache(maxsize=None)
def basis_tables(width,device):
    labels=torch.arange(1<<width,device=device)
    bits=((labels[:,None]>>torch.arange(width,device=device))&1).bool()
    order=[]
    for q in range(width-1):
        order.append(labels^(((labels>>q)&1)<<(q+1)))
    return bits,order


def states(a,b,entangled=True):
    """Explicit batched complex state, independent of parity recurrence."""
    bits,order=basis_tables(a.shape[-1],a.device)
    c,s=(a*.5).cos(),(a*.5).sin()
    psi=torch.where(bits,s.unsqueeze(-2),c.unsqueeze(-2)).prod(dim=-1)
    if entangled:
        for perm in order:
            psi=psi.index_select(-1,perm)
    phase=b@((bits.to(dtype=b.dtype).T)*1.-.5)
    return psi*torch.complex(phase.cos(),phase.sin())


def dense_fidelity(raw,pairs,entangled=True):
    with torch.autocast(device_type=raw.device.type,enabled=False):
        a,b=split_bins(normalized_bins(raw))
        psi=states(a,b,entangled=entangled)
        i,j=pairs.unbind(dim=-1)
        ip=(psi.index_select(-2,i).conj()*psi.index_select(-2,j)).sum(dim=-1)
        return _absolute_squared(ip)


def relation(student,teacher,pairs,values=paired_fidelity):
    student_scores=values(student,pairs)
    with torch.no_grad():
        teacher_scores=values(teacher.detach(),pairs)
    loss=F.huber_loss(student_scores,teacher_scores,delta=1.,reduction="none").mean(dim=-1)
    return WEIGHT*loss,student_scores,teacher_scores
