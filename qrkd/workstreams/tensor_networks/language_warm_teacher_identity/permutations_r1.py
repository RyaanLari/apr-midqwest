"""Contract all 24 intact teacher-vector assignments using only small fitting-state Grams."""
from itertools import permutations
from math import fsum,isfinite,sqrt
from statistics import median

import numpy as np

SLOTS=(0,1,0,2)
MULT=(2,1,1)


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def validate(row):
    h=np.asarray(row["gram"],dtype=np.float64)
    s,t=(np.asarray(row[k],dtype=np.float64) for k in ("student","teacher"))
    check(h.shape==(4,4) and np.isfinite(h).all() and np.array_equal(h,h.T),"Invalid Gram")
    eig=np.linalg.eigvalsh(h)
    check(eig[0]>=-1e-10*max(1.,eig[-1]) and h[0,0]>0,"Gram is not admissible")
    for v in (s,t):
        check(v.shape==(3,) and np.all((0<=v)&(v<=1)),"Fidelity out of range")
    # [base, J01, J12, J01, J23] has a literal signed null direction.
    idx=[0,1,2,1,3]
    null=h[np.ix_(idx,idx)]@np.asarray([0.,1.,0.,-1.,0.])
    check(np.max(np.abs(null))==0,"Duplicated Jacobian failed null check")
    return {"eigenvalues":eig.tolist(),"duplicated_edge_null_linf":float(abs(null).max())}


def measure(row,target):
    h=np.asarray(row["gram"],dtype=np.float64)
    a=np.asarray(MULT)*(np.asarray(row["student"])-np.asarray(target))
    g2=float(h[0,0]);sq=float(a@h[1:,1:]@a);dot=float(h[0,1:]@a)
    rounding=64*np.finfo(float).eps*float(abs(a)@abs(h[1:,1:])@abs(a))
    check(sq>=-rounding,"Negative quadratic norm inconsistent with roundoff")
    rn=sqrt(max(0.,sq));bn=sqrt(g2)
    c=dot/(rn*bn) if rn else None
    check(c is None or (isfinite(c) and abs(c)<=1+2e-10),"Invalid cosine")
    return {"ordinary_l2":bn,"relation_l2":rn,"ratio_to_ordinary":rn/bn,"dot":dot,"cosine":c}


def evaluate(raw,reference=None):
    rows=raw["anchors"]
    check(len(rows)==4,"Four origins required")
    psd=[validate(r) for r in rows]
    native=tuple(range(4))
    targets=[tuple(r["teacher"]) for r in rows]
    ordered=sorted(targets)
    assigned=[]
    for perm in permutations(native):
        reassigned=[targets[j] for j in perm]
        check(sorted(reassigned)==ordered and all(sorted(v[k] for v in targets)==sorted(v[k] for v in reassigned)
              for k in SLOTS),"Edge-role distribution changed")
        metrics=[measure(row,reassigned[i]) for i,row in enumerate(rows)]
        c=[r["cosine"] for r in metrics]
        assigned.append({"assign":list(perm),"fixed":sum(i==j for i,j in enumerate(perm)),
                         "mean_cosine":None if None in c else fsum(c)/4,"anchors":metrics})
    identity=assigned[0];derange=[r for r in assigned if r["fixed"]==0]
    check(len(assigned)==24 and len(derange)==9,"Incorrect permutation enumeration")
    aligned=identity["anchors"]
    if reference is not None:
        for obs,old in zip(aligned,reference["anchors"],strict=True):
            hist=old["full"]
            for k,key in (("ordinary_l2","ordinary_l2"),("relation_l2","relation_lambda4_l2")):
                check(hist[key]>0 and abs(obs[k]/hist[key]-1)<=1e-4,"Historical identity norm differs")
            check(obs["cosine"] is not None and abs(obs["cosine"]-hist["signed_cosine"])<=3e-6,"Historical identity cosine differs")
    for r in assigned:
        for k,v in enumerate(r["anchors"]):
            den=aligned[k]["relation_l2"]
            v["ratio_to_aligned_norm"]=v["relation_l2"]/den if den else None
    out={"permutations":assigned,"PSD":psd,"permutation_count":24,"full_derangements":9,
         "undefined_scores":sum(r["mean_cosine"] is None for r in assigned)}
    if not out["undefined_scores"]:
        scores=[r["mean_cosine"] for r in assigned];s0=scores[0]
        ds=[r["mean_cosine"] for r in derange];greater=sum(v>s0+1e-9 for v in scores)
        ties=sum(abs(v-s0)<=1e-9 for v in scores)
        def stats(vals):return {"min":min(vals),"median":median(vals),"mean":fsum(vals)/len(vals),"max":max(vals)}
        out.update(identity_mean_cosine=s0,identity_rank_interval=[1+greater,greater+ties],identity_tie_count=ties,
                   all_score=stats(scores),derangements_score=stats(ds),identity_minus_derangement_mean=s0-fsum(ds)/9,
                   derangements_norm_ratio_to_identity=[stats([r["anchors"][k]["ratio_to_aligned_norm"] for r in derange]) for k in native])
    return out
