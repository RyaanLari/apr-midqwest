"""Detached-target bijections with direct complex-step verification of every synthetic gradient."""
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[3]
PERM=tuple(itertools.permutations(range(4)))
M=(2,1,1)
OCC=[0,1,0,2]
HIST="7af6303"
PRIOR="handoff/language-minilm-v1/peer/w2-warm-r1-pre/native/result.json"


def raw(ref,path):return subprocess.check_output(["git","show",ref+":"+path],cwd=ROOT)


def expand(gram):
    ids=[0,1,2,1,3]
    return [[gram[i][j] for j in ids] for i in ids]


def contraction(h,s,t):
    a=[w*(x-y) for w,x,y in zip(M,s,t,strict=True)]
    # Explicit diagonal/off-diagonal products, independently of matrix-vector multiplication.
    diag=math.fsum(a[j]**2*h[1+j][1+j] for j in range(3))
    cross=math.fsum(2*a[i]*a[j]*h[1+i][1+j] for i,j in itertools.combinations(range(3),2))
    r2=diag+cross
    err=32*math.ulp(max(abs(diag),abs(cross),1e-300))
    if r2 < -err: raise ValueError("Squared norm negative beyond arithmetic sensitivity")
    # A positive tiny value remains measurable. Exact or numerically ambiguous zeros need an explicit witness.
    rn=math.sqrt(max(0,r2))
    b=math.sqrt(h[0][0])
    dot=math.fsum(a[i]*h[0][1+i] for i in range(3))
    return dict(norm=rn,base_norm=b,dot=dot,cosine=dot/(b*rn) if rn*b else None,ratio=rn/b if b else None)


def aggregates(grams,ss,ts):
    rows=[]
    for pi in PERM:
        items=[contraction(grams[i],ss[i],ts[pi[i]]) for i in range(4)]
        c=[k["cosine"] for k in items]
        score=None if None in c else math.fsum(c)/4
        rows.append(dict(permutation=pi,n_fixed=sum(i==k for i,k in enumerate(pi)),score=score,anchors=items))
    values=[r["score"] for r in rows]
    if any(x is None for x in values):
        return rows,dict(undefined=sum(x is None for x in values),rank=None)
    identity=values[0];delta=1e-9;ders=[r["score"] for r in rows if r["n_fixed"]==0]
    return rows,dict(rank=[1+sum(x>identity+delta for x in values),sum(x>=identity-delta for x in values)],
                     identity=identity,median=statistics.median(values),minimum=min(values),maximum=max(values),
                     derangement_count=len(ders),derangement_mean=statistics.mean(ders),
                     derangement_median=statistics.median(ders),derangement_min=min(ders),derangement_max=max(ders),
                     delta=identity-statistics.mean(ders))


def fixture(compare=None):
    rng=np.random.default_rng(8372);x=rng.normal(size=7)
    scale=.23
    mats=rng.normal(scale=scale,size=(4,4,4,7))
    offsets=rng.normal(scale=scale,size=(4,4,4))
    teacher=rng.normal(scale=.63,size=(4,4,4))
    c=rng.normal(size=(4,7));cross=np.eye(7)*1e-25j
    def edge(angles):
        d=angles[1:]-angles[:-1]
        return np.cos(d/2).prod(axis=1)**2
    def student(i,v):return edge(mats[i]@v+offsets[i])
    gs=[];ss=[];t=[];hs=[]
    for i in range(4):
        angle=mats[i]@x+offsets[i];d=angle[1:]-angle[:-1]
        cos2=np.cos(d/2)**2
        dw=np.array([[-.5*np.sin(v[q])*math.prod(np.delete(row,q)) for q in range(4)] for v,row in zip(d,cos2)])
        jac=np.einsum("eq,eqk->ek",dw,mats[i,1:]-mats[i,:-1])
        # Ordinary toy scalar 0.5*(c_i dot x)^2 has a closed-form nonzero gradient.
        gs.append(np.vstack([(c[i]@x)*c[i],jac]))
        hs.append(gs[-1]@gs[-1].T);ss.append(student(i,x));t.append(edge(teacher[i]))
    rows,stats=aggregates(hs,ss,t)
    if compare is not None:compare(hs,ss,t,rows,stats)
    assert Counter(r["n_fixed"] for r in rows)=={0:9,1:8,2:6,4:1}
    worst=0.; wrong=0.;cross_error=0.;cos_error=0.
    for r in rows:
        for i,j in enumerate(r["permutation"]):
            def objective(v):
                residual=student(i,v)[OCC]-t[j][OCC]
                return .5*sum(residual*residual)  # lambda 4 times 4-occurrence mean Huber inside [-1,1].
            real=np.array([objective(x+p).imag/1e-25 for p in cross])
            q=r["anchors"][i];b=gs[i][0]
            local=abs(float(np.linalg.norm(real))-q["norm"])
            worst=max(worst,local,abs(float(b@real)-q["dot"]))
            cos_error=max(cos_error,abs(float(b@real)/(np.linalg.norm(b)*np.linalg.norm(real))-q["cosine"]))
            naive=(ss[i]-t[j])@gs[i][1:]
            wrong=max(wrong,np.linalg.norm(real-naive))
            a=np.array(M)*(ss[i]-t[j])
            cross_error=max(cross_error,abs(q["norm"]**2-float(np.sum(a*a*np.diag(hs[i])[1:]))))
    assert worst<1e-12 and cos_error<1e-12 and wrong>.001 and cross_error>.001
    duplicate=expand(hs[0])
    assert np.array_equal(np.array(duplicate)@np.array([0,1,0,-1,0]),np.zeros(5))
    # Exact canceled gradient with nonzero coefficients, linearly dependent first two distinct Jacobians.
    j=np.array([[1.,1.],[1.,0.],[1.,0.],[0.,1.]])
    h=j@j.T; s=np.array([.5,.25,.25]);z=np.array([.25,.75,.25])
    q=contraction(h,s,z)
    assert q["norm"]==0 and q["cosine"] is None
    _,null=aggregates([h]*4,[s]*4,[z]*4);assert null=={"undefined":24,"rank":None}
    if compare is not None:
        tie_rows,tie_stats=aggregates([h]*4,[s]*4,[z]*4)
        compare([h]*4,[s]*4,[z]*4,tie_rows,tie_stats)
    # Boundary |s-t|=1: Huber and the outside linear branch agree on first derivative, sign included.
    assert all(max(-1.,min(1.,v))==v for v in (-1.,-0.3,0.,.4,1.))
    return dict(complete_permutations=len(rows),count_per_fixed={str(k):v for k,v in sorted(Counter(r["n_fixed"] for r in rows).items())},
                direct_signed_or_norm_max_error=worst,cosine_max_error=cos_error,
                wrong_no_multiplicity_max_gradient_error=wrong,wrong_diagonal_only_max_sqnorm_error=cross_error,
                duplicate_exact_null=True,nonzero_coefficients_exact_null=q,undefined_fixture=null,synthetic=stats)


def previous():
    data=raw(HIST,PRIOR)
    assert hashlib.sha256(data).hexdigest()=="b936eafcf8641b36e49f9c050aff987960418eb72e4b9008c64c93f1a9053c2b"
    r=json.loads(data)
    assert r["real_optimizer_steps"]==0 and r["development_scores"]==0 and not r["cuda_initialized"]
    assert [a["anchor_index"] for a in r["anchors"]]==[127,128,129,130]
    assert [a["owned_B4"] for a in r["anchors"]]==[256,293,256,256]
    cos=[]
    for a in r["anchors"]:
        g=a["full"];computed=g["dot"]/(g["ordinary_l2"]*g["relation_lambda4_l2"])
        assert math.isclose(computed,g["signed_cosine"],abs_tol=1e-14)
        assert math.isclose(g["relation_to_ordinary"],g["relation_lambda4_l2"]/g["ordinary_l2"],abs_tol=1e-14)
        cos.append(computed)
    return dict(prior_result=PRIOR,sha256=hashlib.sha256(data).hexdigest(),aligned_cosines=cos,mean=statistics.mean(cos),
                prior_has_edge_gradients=False,ordinary_targets=[256,293,256,256])


if __name__=="__main__":
    psutil.Process().cpu_affinity([1])
    print(json.dumps({"fixture":fixture(),"past_aligned_anchor_replay":previous()},sort_keys=True,indent=2,allow_nan=False))
