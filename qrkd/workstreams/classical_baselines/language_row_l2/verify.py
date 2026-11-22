"""Dense state, raw VJP, finite-difference and historical fit archive checks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from objective import COEFFICIENT, EPSILON, normalize_rows, ordered_values, relation_term, semantic_terms
from probe import gate

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"workstreams/classical_baselines/language_complexity_review")]
from check import state
from qrkd import baselines, comparative_language_train as native
from qrkd.language_training import Window

EDGES=((0,1),(1,2),(0,1),(2,3))
WIRE=np.arange(32)%4
HISTORICAL="15b150d4ad61251d01df7b321b3de80a34089f20"
HISTORICAL_MANIFEST="research/evidence/retained/geom001-w2-fit-v1.json"
TRIAL=SimpleNamespace(family="trig_r1",scale=1.,temperature=2,beta=.5,relation_coefficient=.025)
SPEC={"n_qubits":4}
DEF={"huber_delta":1.}


def numpy_rows(raw,mode):
    bins=raw.reshape(len(raw),32,-1).mean(-1)
    norms=np.linalg.norm(bins,axis=-1,keepdims=True)
    div=np.full_like(norms,math.sqrt(32)) if mode=="native" else np.maximum(norms,EPSILON)
    z=bins/div
    return z,div,norms


def dense_edges(raw,pairs,mode):
    z,den,ns=numpy_rows(raw,mode)
    angles=np.column_stack([z[:,WIRE==q].sum(1) for q in range(4)])
    states=np.array([state(angle[None,:]) for angle in angles])
    d=np.array([angles[i]-angles[j] for i,j in pairs])
    scores=np.array([(states[i]@states[j])**2 for i,j in pairs])
    return scores,d,z,den,ns


def reference(s,t,sp=EDGES,tp=EDGES,mode="row_l2",seed=None):
    sk,d,z,den,norm=dense_edges(s,sp,mode)
    tk=dense_edges(t,tp,mode)[0]
    err=sk-tk
    # PSD fidelity scores lie in [0,1], where Huber delta=1 is half squared error.
    loss=.5*np.mean(np.square(err))*COEFFICIENT
    cotangent=COEFFICIENT*err/len(err) if seed is None else seed
    factors=np.cos(d*.5)**2
    delta_score=np.array([-.5*np.sin(d[:,q])*factors[:,np.arange(4)!=q].prod(axis=1) for q in range(4)]).T
    g=np.zeros((len(s),4))
    for e,(i,j) in enumerate(sp):
        v=cotangent[e]*delta_score[e]
        g[i]+=v
        g[j]-=v
    adj=g[:,WIRE]
    if mode=="row_l2":
        adj=adj-np.where(norm>EPSILON,np.sum(adj*z,axis=1,keepdims=True)*z,0)
    w=s.shape[1]//32
    return sk,tk,float(loss),np.repeat(adj/den/w,w,axis=1)


def as_tensor(value,dtype=torch.float64):
    return torch.tensor(value,dtype=dtype,requires_grad=True)


def pooled(x):
    return x.reshape(len(x),32,-1).mean(-1)


def max_error(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def measure_direct(s,t,dtype,sp=EDGES,tp=EDGES):
    lhs,rhs=as_tensor(s,dtype),as_tensor(t,dtype)
    p=torch.tensor(sp,dtype=torch.long)
    q=torch.tensor(tp,dtype=torch.long)
    left_bins,right_bins=pooled(lhs),pooled(rhs)
    sv=ordered_values(left_bins,p,baselines)
    tv=ordered_values(right_bins.detach(),q,baselines)
    svjp_weights=torch.tensor([.3,-.4,.8,-.6],dtype=dtype)
    aux=relation_term(left_bins,right_bins,p,q,baselines)
    gl,gt=torch.autograd.grad(COEFFICIENT*aux,(lhs,rhs),allow_unused=True,retain_graph=True)
    gv=torch.autograd.grad(sv@svjp_weights,lhs)[0]
    sk,tk,loss,lg=reference(s,t,sp,tp)
    vg=reference(s,t,sp,tp,seed=svjp_weights.numpy())[3]
    out=dict(dtype=str(dtype),score_max_abs=max(max_error(sk,sv.detach()),max_error(tk,tv)),
             weighted_huber_abs=abs(loss-float(aux.detach())*COEFFICIENT),
             weighted_huber_raw_vjp_max_abs=max_error(lg,gl),signed_score_raw_vjp_max_abs=max_error(vg,gv),
             weighted_huber_gradient_l2=float(gl.norm()),teacher_grad_is_none=gt is None,
             raw_norm_gradient_dot=(gl.detach()*lhs.detach()).sum(-1).tolist())
    assert gt is None and np.isfinite(gl.detach()).all() and np.isfinite(gv.detach()).all()
    assert out["score_max_abs"] <= (3e-6 if dtype==torch.float32 else 1e-11)
    tol=3e-7 if dtype==torch.float32 else 1e-11
    assert max(out["weighted_huber_abs"],out["weighted_huber_raw_vjp_max_abs"],out["signed_score_raw_vjp_max_abs"])<=tol
    assert max(map(abs,out["raw_norm_gradient_dot"])) < tol
    return out


def finite_differences(rng,s,t):
    x,y=as_tensor(s),as_tensor(t)
    p=torch.tensor(EDGES)
    def value(a):
        return COEFFICIENT*relation_term(pooled(a),pooled(y),p,p,baselines)
    gradient=torch.autograd.grad(value(x),x)[0].numpy()
    reference_gradient=reference(s,t)[3]
    # Compare central differences of independently simulated states with live PyTorch gradients.
    dirs=[r/np.linalg.norm(r) for r in (rng.standard_normal(s.shape) for _ in range(3))]
    for i,j in ((0,0),(1,130),(3,383)):
        d=np.zeros_like(s)
        d[i,j]=1
        dirs.append(d)
    records=[]
    for d in dirs:
        eps=1e-5
        numerical=(reference(s+eps*d,t)[2]-reference(s-eps*d,t)[2])/(2*eps)
        measured=float(np.sum(d*gradient))
        analytic=float(np.sum(d*reference_gradient))
        assert math.isclose(numerical,measured,rel_tol=3e-6,abs_tol=2e-10)
        assert math.isclose(analytic,measured,rel_tol=1e-9,abs_tol=1e-11)
        records.append(dict(fd=numerical,autograd=measured,analytic=analytic))
    return records


def epsilon_cases():
    h=1e-5
    vector=np.zeros((1,32)); vector[0,:3]=[.31,-.23,.17]
    direction=np.zeros((1,32)); direction[0,:3]=[.51,.37,-.11]
    def value(q):
        return float(((as_tensor(q*EPSILON)*0+normalize_rows(as_tensor(q*EPSILON)))*as_tensor(vector)).sum().detach())
    receipts={}
    for name,small in (("zero",[0.,0.]),("below",[.2,-.1]),("above",[1.6,.2])):
        q=np.zeros((1,32)); q[0,:2]=small
        x=as_tensor(q*EPSILON)
        u=(normalize_rows(x)*as_tensor(vector)).sum()
        g=torch.autograd.grad(u,x)[0]
        tangent=float(((g*EPSILON)*torch.tensor(direction)).sum())
        fd=(value(q+h*direction)-value(q-h*direction))/(2*h)
        assert math.isclose(tangent,fd,rel_tol=1e-8,abs_tol=1e-10)
        receipts[name]=dict(epsilon_scaled_autograd=tangent,central_fd=fd)
    q=np.eye(1,32)
    x=as_tensor(q*EPSILON)
    y=normalize_rows(x)[0,0]
    g=float(torch.autograd.grad(y,x)[0][0,0]*EPSILON)
    lhs=float((y-normalize_rows(as_tensor(q*EPSILON*(1-h)))[0,0]).detach())/h
    rhs=float((normalize_rows(as_tensor(q*EPSILON*(1+h)))[0,0]-y).detach())/h
    assert abs(lhs-1)<1e-9 and abs(rhs)<1e-9 and abs(g)<1e-9
    receipts["exact_kink"]=dict(left_radial=lhs,right_radial=rhs,pytorch_scaled_radial_vjp=g)
    x=as_tensor(np.zeros((1,32)),torch.float16)
    y=normalize_rows(x)
    half_grad=torch.autograd.grad(y[0,0],x)[0]
    assert y.dtype==torch.float32 and torch.isfinite(y).all()
    receipts["adversarial_half_input"]=dict(forward_dtype=str(y.dtype),
             finite_forward=bool(torch.isfinite(y).all()),fp16_leaf_gradient_finite=bool(torch.isfinite(half_grad).all()))
    return receipts


def nuisance(rng,s,t):
    p=torch.tensor(EDGES)
    original,other=as_tensor(s),as_tensor(t)
    s_scale=torch.tensor([.7,4.2,.2,2.5])[:,None]
    t_scale=torch.tensor([1.5,2.7,.2,.8])[:,None]
    lhs=relation_term(pooled(original),pooled(other),p,p,baselines)
    changed=relation_term(pooled(original*s_scale),pooled(other*t_scale),p,p,baselines)
    base=reference(s,t,mode="native")[2]
    scaled_base=reference(s*s_scale.numpy(),t*t_scale.numpy(),mode="native")[2]
    assert abs(float((lhs-changed).detach()))<1e-12 and abs(base-scaled_base)>1e-6
    perm=np.array([2,0,3,1])
    aligned=torch.tensor(np.argsort(perm)[np.array(EDGES)],dtype=torch.long)
    fixed=relation_term(pooled(original),pooled(other[perm]),p,aligned,baselines)
    wrong=relation_term(pooled(original),pooled(other[perm]),p,p,baselines)
    assert float(lhs.detach())==float(fixed.detach()) and abs(float((lhs-wrong).detach()))>1e-7
    single=as_tensor(np.repeat(s[[0]],4,axis=0))
    equal_teacher=as_tensor(np.repeat(t[[0]],4,axis=0))
    eq=relation_term(pooled(single),pooled(equal_teacher),p,p,baselines)
    g,gt=torch.autograd.grad(eq,(single,equal_teacher),allow_unused=True)
    assert eq.item()==0 and g.abs().max().item()==0 and gt is None
    a,b=rng.normal(size=(4,32)),rng.normal(size=(4,32))
    views={}
    for dt in (torch.float16,torch.bfloat16):
        a0=as_tensor(a,dt)
        b0=as_tensor(b,dt)
        loss=relation_term(a0,b0,p,p,baselines)
        ga,gb=torch.autograd.grad(loss,(a0,b0),allow_unused=True)
        assert loss.dtype==torch.float32 and bool(torch.isfinite(ga).all()) and gb is None
        views[str(dt)]=dict(forward_dtype=str(loss.dtype),student_gradient_dtype=str(ga.dtype),
                            finite_student_gradient=True)
    assert torch.equal(p[0],p[2])
    return dict(positive_row_scale_raw_huber_discrepancy=float(abs((lhs-changed).detach())),
                native_weighted_huber_changes_by=abs(base-scaled_base),
                realigned_raw_huber_discrepancy=float(abs((lhs-fixed).detach())),
                stale_order_raw_huber_delta=float(abs((lhs-wrong).detach())),
                all_rows_equal_weighted_huber=float(eq.detach()),all_rows_equal_coordinate_max_abs=0.,
                duplicate_occurrences=len(EDGES)-len(set(EDGES)),mixed_dtype=views)


def archived_cell(s,t,window,mode):
    ht=t.clone().requires_grad_(True)
    hs=s.clone().requires_grad_(True)
    collate=native.collate((window,),50256,torch.device("cpu"))
    actual,plan=(native._semantic_terms(hs,ht,window,TRIAL,SPEC,DEF,{}) if mode=="native" else
                 semantic_terms(native,hs,ht,window))
    offsets=tuple(r["offset"]-window.start for r in plan["keys"])
    assert offsets==(1,42,85,126) and all(collate[2][0,q].item() for q in offsets)
    assert tuple(plan["pairs"])==EDGES
    sk,tk,wanted,ref=reference(s[0,list(offsets)].double().numpy(),t[0,list(offsets)].double().numpy(),mode=mode)
    raw=actual["relation"]
    g,gt=torch.autograd.grad(COEFFICIENT*raw,(hs,ht),allow_unused=True)
    got=g[0,list(offsets)].detach().numpy()
    masked=g.clone()
    masked[0,list(offsets)]=0
    assert gt is None and not masked.count_nonzero().item()
    err=abs(float(raw.detach())*COEFFICIENT-wanted)
    grad_err=max_error(ref,got)
    assert err<=3e-6 and grad_err<=3e-7
    return dict(raw_huber=float(raw.detach()),weighted_huber=float(raw.detach())*COEFFICIENT,
                weighted_huber_dense_abs=err,weighted_raw_vjp_max_abs=grad_err,
                student_scores_dense=sk.tolist(),teacher_scores_dense=tk.tolist(),
                signed_residuals=(sk-tk).tolist(),weighted_raw_gradient_l2=float(g.norm()),plan=plan)


def read_bound_archives(bank):
    manifest=json.loads(subprocess.check_output(
        ["git","show",f"{HISTORICAL}:{HISTORICAL_MANIFEST}"],cwd=ROOT))
    receipt={}
    for seed in (104729,104759):
        paths=[bank/f"fit-bank-{seed}.pt",bank/f"fit-seed-{seed}.json"]
        refs={p.name:manifest["files"][p.name] for p in paths}
        for p in paths:
            data=p.read_bytes()
            assert hashlib.sha256(data).hexdigest()==refs[p.name]["sha256"] and len(data)==refs[p.name]["bytes"]
        pack=torch.load(paths[0],map_location="cpu",weights_only=True)
        old=json.loads(paths[1].read_bytes())
        w=Window(**pack["first_row"])
        assert old["seed"]==seed and w.document_id.startswith("wikitext2:train:")
        s,t=(pack[f"native_{role}"] for role in ("student","teacher"))
        assert s.dtype==t.dtype==torch.float32 and s.shape==(1,128,384) and t.shape==(1,128,768)
        assert pack["valid_attention"].all() and pack["valid_attention"].dtype==torch.bool
        modes={}
        for mode,arm in (("native","base"),("row_l2","normalization")):
            x=archived_cell(s,t,w,mode)
            r=next(row for row in old["cells"] if row["arm"]==arm and row["slot"]==0)
            assert r["available"] and x["plan"]["keys"]==r["plan"]["keys"]
            assert [list(e) for e in x["plan"]["pairs"]]==r["plan"]["pairs"]==r["plan"]["teacher_pairs"]
            assert abs(x["raw_huber"]-r["loss"])<3e-6
            assert abs(x["weighted_huber"]-r["weighted_loss"])<3e-7
            metrics=list(r["gradient_paths"].values())
            x["historical_selected_parameter_ratio"]=math.hypot(*(z["relation_l2"] for z in metrics))/math.hypot(*(z["anchor_l2"] for z in metrics))
            x["historical_scalar_abs"]=abs(x["raw_huber"]-r["loss"])
            modes[mode]=x
        assert modes["native"]["plan"]==modes["row_l2"]["plan"]
        receipt[str(seed)]={"refs":refs,"source_state":old["anchor_after_one_step_sha256"],"geometry":modes}
    return receipt


def gate_checks():
    cases={}
    def rows(ratio):
        return [dict(anchor_index=i,ordinary_l2=1.0,native_weighted_l2=.0002,row_l2_weighted_l2=ratio,
                     identity_verified=True,scalars_finite=True) for i in range(4)]
    for name,ratio,expect in (("lower",.01,True),("upper",.10,True),("below",.009,False),("above",.11,False)):
        got=gate(rows(ratio))["inside_registered_band"]
        assert got is expect
        cases[name]=got
    for name,bad in (("nonfinite",rows(math.inf)),("zero",rows(0.)),("reordered",list(reversed(rows(.03))))):
        try:
            gate(bad)
        except ValueError:
            cases[name]="rejected"
        else:
            raise AssertionError(name)
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng=np.random.default_rng(20261122)
    s,t=rng.normal(size=(4,384)),rng.normal(size=(4,768))
    synthetic={
        "float64":measure_direct(s,t,torch.float64),
        "float32":measure_direct(s.astype(np.float32),t.astype(np.float32),torch.float32),
        "independent_finite_differences":finite_differences(rng,s,t),
        "near_epsilon":epsilon_cases(),
        "nuisance":nuisance(rng,s,t),
        "gate_boundaries":gate_checks(),
    }
    receipt={"scope":"synthetic and hash-verified fit hidden archives only","torch":torch.__version__,
             "numpy":np.__version__,"device":"cpu","thread_count":torch.get_num_threads(),
             "cuda_initialized":torch.cuda.is_initialized(),"model_forwards":0,"optimizer_steps":0,
             "development_scores":0,"historical_retention":HISTORICAL,
             "synthetic":synthetic,"archives":read_bound_archives(args.archive_root)}
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print("Verified independent dense scores, live raw gradients, native identity and fixed gate boundaries.")


if __name__=="__main__":
    main()
