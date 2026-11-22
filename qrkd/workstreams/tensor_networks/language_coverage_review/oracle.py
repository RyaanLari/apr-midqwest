"""Independent R1 product and gradient on raw rows. No campaign code imports."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    document_id: str
    epoch: int
    start: int
    first_target: int
    ids: tuple


def positions(w):
    n = len(w.ids)
    start = w.first_target - w.start - 1
    valid = list(range(start, n-1))
    if len(valid) <= 3:
        return valid
    preferred = (1, n//3, (2*n)//3, n-2)
    if min(preferred) >= start and len(set(preferred)) == 4:
        return list(preferred)
    return [valid[(j*(len(valid)-1))//3] for j in range(4)]


def edges(w):
    pos = positions(w)
    return [(pos[i],pos[j]) for i,j in [(0,1),(1,2),(0,1),(2,3)] if j < len(pos)]


def angles(raw):
    """Explicit equal-width consecutive bin means, then every fourth bin on a wire."""
    raw = np.asarray(raw, dtype=np.float64)
    length, width = raw.shape
    if width % 32 or width < 32:
        raise ValueError("Native binning requires 32 positive equal width bands.")
    chunks = np.split(raw,32,axis=1)
    return np.stack([sum(chunks[b].mean(axis=1) for b in range(q,32,4))/np.sqrt(32) for q in range(4)],axis=1)


def pair(a,b):
    delta = a-b
    factors = np.cos(.5*delta)**2
    val = np.prod(factors)
    da = np.array([-.5*np.sin(delta[q])*np.prod(np.delete(factors,q)) for q in range(4)])
    return val,da


def objective(windows, students, teachers, coefficient=4.):
    count = sum(len(edges(w)) for w in windows)
    value = 0.
    gradients = []
    detail = []
    for w,s,t in zip(windows,students,teachers,strict=True):
        aa,bb = angles(s),angles(t)
        row_grad = np.zeros_like(aa)
        rows = []
        row_sum = 0.
        for i,j in edges(w):
            x,dx = pair(aa[i],aa[j])
            y,_ = pair(bb[i],bb[j])
            err = x-y
            hub = .5*err*err if abs(err)<=1 else abs(err)-.5
            row_sum += hub
            g = coefficient*np.clip(err,-1,1)*dx/count
            row_grad[i] += g
            row_grad[j] -= g
            rows.append((i,j,float(x),float(y),float(hub)))
        bins = np.tile(row_grad,(1,8))
        bin_width = s.shape[1]//32
        grad = np.repeat(bins,bin_width,axis=1)/(bin_width*np.sqrt(32))
        gradients.append(grad)
        detail.append(dict(document=w.document_id,start=w.start,positions=positions(w),count=len(rows),
                           edges=rows,raw_loss_sum=float(row_sum)))
        value += coefficient*row_sum/max(count,1)
    return value,gradients,detail


def synthetic():
    gen=np.random.default_rng(741296)
    # One owned token, two, three, six. The last owned predictor in each is n-2.
    ws=[Window("article-A",0,7,12,tuple(range(6))),Window("article-B",0,17,22,tuple(range(7))),
        Window("article-C",0,10,15,tuple(range(8))),Window("article-D",0,23,26,tuple(range(9)))]
    ss=[gen.normal(size=(12,96))*(.43+i*.46) for i in range(4)]
    tt=[gen.normal(size=(12,160))*(.63+i*.37) for i in range(4)]
    val,gg,detail=objective(ws,ss,tt)
    assert [r["count"] for r in detail]==[0,2,3,4]
    direction=[gen.normal(size=s.shape) for s in ss]
    delta=2e-5
    p=objective(ws,[s+delta*d for s,d in zip(ss,direction)],tt)[0]
    m=objective(ws,[s-delta*d for s,d in zip(ss,direction)],tt)[0]
    signed=sum(np.vdot(g,d) for g,d in zip(gg,direction))
    residual=abs((p-m)/(2*delta)-signed)
    assert residual < 1e-8
    unweighted=4*sum(r["raw_loss_sum"]/max(r["count"],1) for r in detail)/4
    active_means=4*sum(r["raw_loss_sum"]/r["count"] for r in detail if r["count"])/3
    assert min(abs(unweighted-val),abs(active_means-val))>1e-4
    assert all(np.all(g[[t for t in range(len(g)) if t not in positions(w)]]==0) for w,g in zip(ws,gg))
    wrong=[(r["edges"][0][-1] if r["count"] else 0.) for r in detail]
    distinct=4*(sum(r["raw_loss_sum"] for r in detail)-sum(wrong))/(9-3)
    assert abs(distinct-val)>1e-4
    for i,w in enumerate(ws):
        for k in range(len(ss[i])):
            if k not in positions(w):
                ss[i][k]+=134.
                tt[i][k]-=221.
    new,gnew,_=objective(ws,ss,tt)
    assert new==val and all(np.array_equal(a,b) for a,b in zip(gg,gnew))
    ret=objective([ws[0]],ss[:1],tt[:1])
    assert ret[0]==0 and not np.any(ret[1][0])
    return ws,ss,tt,{"edges_per_row":[r["count"] for r in detail],"value":val,"signed_vjp":float(signed),
                       "centered_fd_abs_error":float(residual),"mean_of_means_all4":unweighted,
                       "mean_of_means_active3":active_means,"dedup_wrong_value":float(distinct),"all_empty":ret[0]}
