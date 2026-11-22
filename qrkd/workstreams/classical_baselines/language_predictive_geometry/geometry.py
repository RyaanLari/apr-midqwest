"""Frozen teacher-hidden and next-token distribution geometry."""
from itertools import combinations, permutations
import math

import numpy as np

EDGES=tuple(combinations(range(4),2))
NATIVE=((0,1),(1,2),(0,1),(2,3))
PERMUTATIONS=tuple(permutations(range(4)))
TOLERANCE=1e-12
METHODS=("native_r1","row_l2_r1","hidden_cosine")


def edge_distances_from_logits(logits):
    """The same FP64 routine supports synthetic and full native vocabularies."""
    logits=np.asarray(logits,dtype=np.float64)
    if logits.ndim!=2 or logits.shape[0]!=4 or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits from four causal predictors")
    shifted=(logits-logits.max(axis=1,keepdims=True))/2
    log_prob=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    mass=np.exp(log_prob)
    if not np.isfinite(log_prob).all() or not np.allclose(mass.sum(axis=1),1,rtol=0,atol=1e-13):
        raise ValueError("Unnormalizable vocabulary logits")
    result=[]
    for i,j in EDGES:
        mix=np.logaddexp(log_prob[i],log_prob[j])-math.log(2)
        value=.5*(np.dot(mass[i],log_prob[i]-mix)+np.dot(mass[j],log_prob[j]-mix))
        if value < -1e-14 or value > math.log(2)+1e-14:
            raise ValueError("JS outside its analytic range")
        result.append(float(np.clip(value,0,math.log(2))))
    return np.array(result)


def probability_js(logits):
    """Independent direct probability identity for first-window numerical agreement."""
    rows=np.array(logits,dtype=np.float64)/2
    weights=np.exp(rows-rows.max(axis=1,keepdims=True))
    p=weights/weights.sum(axis=1,keepdims=True)
    out=[]
    for i,j in EDGES:
        m=(p[i]+p[j])/2
        value=0.
        for k in (i,j):
            keep=p[k]>0
            value+=float(np.sum(p[k,keep]*np.log(p[k,keep]/m[keep])))
        out.append(.5*value)
    return np.array(out)


def _states(angles):
    states=[]
    for row in angles:
        v=np.ones(1)
        for a in row:
            c,s=math.cos(a/2),math.sin(a/2)
            rotation=np.array([[c,-s],[s,c]])
            v=np.kron(v,rotation@np.array([1.,0.]))
        # Apply the explicit adjacent CNOT permutations, one gate at a time.
        for q in range(3):
            flip=1<<(2-q)
            control=1<<(3-q)
            order=np.arange(16)
            order[(order&control)!=0]^=flip
            v=v[order]
        states.append(v)
    return np.array(states)


def hidden_distances(hidden,verify=False):
    h=np.asarray(hidden,dtype=np.float64)
    if not h.shape==(4,768) or not np.isfinite(h).all():
        raise ValueError("Expected four final-layer teacher hidden rows")
    want={}
    parity={}
    bins=h.reshape(4,32,24).mean(axis=2)
    for name in METHODS[:2]:
        denom=math.sqrt(32) if name=="native_r1" else np.maximum(np.linalg.norm(bins,axis=1,keepdims=True),1e-12)
        prepared=bins/denom
        wire=prepared.reshape(4,8,4).sum(axis=1)
        diff=np.array([(prepared[i]-prepared[j]).reshape(8,4).sum(axis=0) for i,j in EDGES])
        value=1-np.prod(np.cos(diff*.5)**2,axis=1)
        want[name]=value
        if verify:
            state=_states(wire)
            other=np.array([1-(state[i]@state[j])**2 for i,j in EDGES])
            err=float(np.max(abs(value-other)))
            if err>1e-12:
                raise ArithmeticError("Closed form and explicit 16-state gates disagree")
            parity[name]=dict(dense_fidelity_error=err)
    norm=np.linalg.norm(h,axis=1)
    want["hidden_cosine"]=None if np.any(norm==0) else np.array(
        [1-np.clip((h[i]@h[j])/(norm[i]*norm[j]),-1.,1.) for i,j in EDGES])
    return want,parity


def midranks(values):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=1 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError("Rank inputs must be nonempty, finite and one-dimensional")
    order=np.argsort(x,kind="stable")
    rank=np.zeros_like(x)
    start=0
    while start<len(order):
        stop=start+1
        while stop<len(order) and x[order[stop]]-x[order[start]]<=TOLERANCE:
            stop+=1
        rank[order[start:stop]]=(start+stop+1)/2
        start=stop
    return rank


def spearman(x,y):
    if x is None or y is None:
        return None
    left=x-x.mean()
    right=y-y.mean()
    denom=np.linalg.norm(left)*np.linalg.norm(right)
    return float(np.clip((left@right)/denom,-1,1)) if denom else None


def _sums(supports):
    sums=np.zeros(1)
    for values in supports:
        sums=(sums[:,None]+np.asarray(values)[None,:]).ravel()
    return sums


def exact_tail(supports,observed,two_sided=False):
    """Use exact combinatorial counts and a fixed tolerance on floating summed correlations."""
    n=len(supports)
    if n==0 or any(not len(x) for x in supports) or not math.isfinite(observed):
        raise ValueError("Needs at least one finite null value per required window")
    a=_sums(supports[:n//2])
    b=np.sort(_sums(supports[n//2:]))
    total=len(a)*len(b)
    if two_sided:
        cut=abs(observed)-TOLERANCE
        if cut<=0:
            count=total
        else:
            hi=len(b)-np.searchsorted(b,cut-a,side="left")
            lo=np.searchsorted(b,-cut-a,side="right")
            count=int((hi+lo).sum())
    else:
        count=int((len(b)-np.searchsorted(b,observed-TOLERANCE-a,side="left")).sum())
    return dict(total_endpoint_permutations=total,tail_count=count,permutation_tail_fraction=count/total,
                two_sided=two_sided,null_mean_rho=float(sum(np.mean(x) for x in supports)/n),
                null_sd_mean_rho=float(math.sqrt(sum(np.var(x) for x in supports))/n),
                support_counts=[len(x) for x in supports])


def edge_index(edges):
    lookup={p:j for j,p in enumerate(EDGES)}
    return np.array([lookup[tuple(sorted(p))] for p in edges])


def _view(windows,edges):
    selection=edge_index(edges)
    per_window=[]
    per_permutation=[]
    direct=[]
    for w,distances,js in windows:
        cache_ranks={k:(None if v is None else midranks(v[selection])) for k,v in distances.items()}
        js_ranks=midranks(js[selection])
        observed={m:spearman(cache_ranks[m],js_ranks) for m in METHODS}
        relabel=[]
        for p in PERMUTATIONS:
            indexes=edge_index((p[i],p[j]) for i,j in edges)
            p_ranks=midranks(js[indexes])
            relabel.append({m:spearman(cache_ranks[m],p_ranks) for m in METHODS})
        direct.append(spearman(cache_ranks["row_l2_r1"],cache_ranks["native_r1"]))
        per_window.append(dict(batch_index=w,js_ranks=js_ranks.tolist(),rank_spearman=observed,
                         rank_vectors={k:None if v is None else v.tolist() for k,v in cache_ranks.items()},
                         row_l2_vs_native_spearman=direct[-1]))
        per_permutation.append(relabel)
    summary={}
    for m in METHODS:
        observed=[r["rank_spearman"][m] for r in per_window]
        if any(v is None for v in observed):
            summary[m]=dict(mean_rho=None,reason="required rank variance or hidden norm unavailable")
        else:
            support=[[p[m] for p in r if p[m] is not None] for r in per_permutation]
            summary[m]=dict(mean_rho=math.fsum(observed)/len(windows),**exact_tail(support,math.fsum(observed)))
    terms=[r["rank_spearman"] for r in per_window]
    if all(r["native_r1"] is not None and r["row_l2_r1"] is not None for r in terms):
        diff=math.fsum(r["row_l2_r1"]-r["native_r1"] for r in terms)
        same_perm=[[p["row_l2_r1"]-p["native_r1"] for p in row if p["row_l2_r1"] is not None and p["native_r1"] is not None]
                   for row in per_permutation]
        summary["paired_row_l2_minus_native"]=dict(mean_rho_difference=diff/len(windows),
                                                    **exact_tail(same_perm,diff,two_sided=True))
    else:
        summary["paired_row_l2_minus_native"]=dict(mean_rho_difference=None)
    return dict(edge_occurrences=edges,unique_edges=list(dict.fromkeys(edges)),correlations=per_window,
                mean_row_l2_vs_native_spearman=None if any(v is None for v in direct) else math.fsum(direct)/len(direct),
                summary=summary)


def measure(windows):
    data=[(i,d,np.asarray(js,dtype=np.float64)) for i,d,js in windows]
    if not data or len(set(i for i,_,_ in data))!=len(data):
        raise ValueError("Expected unique nonempty window IDs")
    return dict(all_unique_edges=_view(data,EDGES),native_duplicate_occurrences=_view(data,NATIVE))
