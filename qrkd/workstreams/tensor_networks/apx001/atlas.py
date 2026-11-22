"""CPU float64 physical-state reference and separated native-coordinate pair VJPs."""
import hashlib
import math
import time
import numpy as np
import torch
from qrkd import truncated_mps as tn

def wire_angles(leaf,kind,n):
    if kind=="wikitext":
        features=leaf.reshape(len(leaf),32,-1).mean(-1)
    else:
        features=leaf.flatten(1)
    return features.reshape(len(leaf),-1,n).sum(1)


def dense_states(angles,r,measurement):
    n=angles.shape[1]
    batch=len(angles)
    state=torch.zeros((batch,2**n),dtype=angles.dtype)
    state[:,0]=1.
    bit=torch.arange(2**n)
    cs,ss=(angles/2).cos(),(angles/2).sin()
    for rep in range(r):
        for q in range(n):
            old=state.reshape(batch,2**q,2,-1)
            l,h=old.unbind(2)
            c,s=cs[:,q,None,None],ss[:,q,None,None]
            state=torch.stack([c*l-s*h,s*l+c*h],dim=2).reshape(batch,-1)
        if rep==r-1 and measurement=="fidelity":
            continue
        for q in range(n-1):
            control=n-1-q
            perm=bit ^ (((bit>>control)&1) << (control-1))
            state=state[:,perm]
    return state


def dense_reference(raw,pp,kind,spec):
    pr=torch.from_numpy(pp.copy())
    leaf=raw[pr.reshape(-1)].detach().requires_grad_()
    angles=wire_angles(leaf,kind,spec.n_qubits)
    state=dense_states(angles,spec.repetitions,spec.measurement)
    if spec.measurement=="fidelity":
        k=(state[::2]*state[1::2]).sum(-1).square()
    else:
        mat=state.reshape(len(state),2,-1)
        rho=mat@mat.transpose(-2,-1)
        k=(rho[::2]*rho[1::2]).sum((1,2))
    g,=torch.autograd.grad(k.sum(),leaf)
    matrix=state.detach().reshape(len(state),2**(spec.n_qubits//2),-1)
    probs=torch.linalg.svdvals(matrix).square()
    entropy=-torch.where(probs>0,probs*torch.log2(probs),0.).sum(-1)
    return k.detach().numpy(),g.reshape(len(pp),-1).numpy(),entropy.reshape(-1,2).numpy()


def approximate(raw,pp,kind,spec,budget,guard):
    """Run a shared-row forward first. Preserve unavailable derivatives per pair."""
    ids,inverse=np.unique(pp,return_inverse=True)
    pairs=torch.from_numpy(inverse.reshape(-1,2).astype(np.int64))
    used=torch.from_numpy(ids)
    exe=tn.TruncationSpec(budget,min_relative_cutoff_gap=guard,min_relative_qr_sigma=guard)
    result=tn.pair_values(wire_angles(raw[used],kind,spec.n_qubits),pairs,spec,exe)
    by_row={}
    for sample in result.metadata["factorization_events"]:
        events=sample["events"]
        sv=[e for e in events if e["kind"]=="schmidt_cut"]
        qr=[e for e in events if e["kind"]!="schmidt_cut"]
        bad=[e for e in events if not e["gradient_supported"]]
        by_row[sample["bank_row"]]={"weight":max((e["discarded_relative_weight"] for e in sv),default=0.),
                "min_gap":min((e["relative_condition"] for e in sv),default=None),
                "min_qr":min((e["relative_condition"] for e in qr),default=None),
                "unsupported":bad[0]["kind"] if bad else None,"cuts":len(sv)}
    empty={"weight":0.,"min_gap":None,"min_qr":None,"unsupported":None,"cuts":0}
    endpoint=[[by_row.get(i,empty) for i in pair] for pair in pairs.tolist()]
    supported=np.array([all(e["unsupported"] is None for e in pair) for pair in endpoint],dtype=bool)
    grads={}
    checked=None
    if (~supported).any():
        i=int(np.where(~supported)[0][0])
        try:
            tn.input_vjp(wire_angles(raw[torch.from_numpy(pp[i])],kind,spec.n_qubits),
                         torch.tensor([[0,1]]),raw.new_ones(1),spec,exe)
        except tn.UnsupportedTruncationGradient as err:
            checked=err.event["kind"]
        else:
            raise AssertionError("Live guard failed to confirm flagged preflight")
    # Chunk occurrence-expanded leaves to bound the reverse tape and retain exact per-pair gradients.
    safe=np.flatnonzero(supported)
    maxerr=0.
    chunks=0
    for ix in np.array_split(safe,(len(safe)+15)//16) if len(safe) else []:
        leaf=raw[torch.from_numpy(pp[ix].reshape(-1))].detach().requires_grad_()
        idx=torch.arange(len(leaf)).reshape(-1,2)
        values=tn.pair_values(wire_angles(leaf,kind,spec.n_qubits),idx,spec,exe).values
        g,=torch.autograd.grad(values.sum(),leaf)
        actual=values.detach().numpy()
        maxerr=max(maxerr,float(np.max(np.abs(actual-result.values.detach().numpy()[ix]))))
        g=g.reshape(len(ix),-1).numpy()
        grads.update(zip(ix,g))
        chunks+=1
    assert maxerr<5e-11
    return result.values.detach().numpy(),grads,endpoint,{"path":result.metadata["execution_path"],
            "max_bond":max(result.metadata["actual_internal_bonds"],default=1),"unique_preflight_rows":len(ids),
            "preflight_pair_forwards":len(pp),"vjp_pair_forwards":len(safe),"vjp_pairs":len(safe),
            "extra_guard_checks":int(checked is not None),"guard_checked_kind":checked,"reverse_chunks":chunks,
            "max_forward_live_vs_preflight":maxerr,
            "preflight_cut_events":sum(x["cuts"] for x in by_row.values()),
            "preflight_logical_final_site_bytes":result.metadata["logical_final_site_bytes"]}


def pair_metrics(k,g,ent,ka,ga,end,cfg):
    abs_k=abs(ka-k)
    n=float(np.linalg.norm(g))
    record={"exact_k":float(k),"k":float(ka),"signed_delta_k":float(ka-k),"abs_k":float(abs_k),
            "relative_k":float(abs_k/max(abs(k),cfg["value_floor"])),"norm_exact":n,
            "entropy_endpoints_bits":ent.tolist(),"endpoint":end,"gradient_supported":ga is not None}
    if ga is None:
        return record
    na=float(np.linalg.norm(ga))
    e=ga-g
    ne=float(np.linalg.norm(e))
    floor=cfg["gradient_floor"]
    cosine=None if min(n,na)<=floor else float(np.clip(np.dot(g,ga)/(n*na),-1,1))
    record.update(norm_approx=na,norm_delta=na-n,grad_l2=ne,grad_linf=float(np.max(np.abs(e))),
                  relative_grad=ne/max(n,floor),cosine=cosine,both_stationary=max(n,na)<=floor,
                  one_stationary=(min(n,na)<=floor<max(n,na)),exact_dot_error=float(np.dot(g,e)))
    return record


def quantiles(v,levels):
    if not v:
        return None
    return {f"p{int(round(x*100)):02}":float(np.quantile(v,x)) for x in levels}


def summarize(rows,cfg):
    good=[r for r in rows if r["gradient_supported"]]
    vals=lambda k,rr:[v[k] for v in rr if v.get(k) is not None]
    couples=[]
    for vtol in cfg["value_tolerances"]:
        for gtol in cfg["grad_relative_tolerances"]:
            couples.append({"value_tolerance":vtol,"gradient_tolerance":gtol,
                "both_pass":sum(r["abs_k"]<=vtol and r["relative_grad"]<=gtol for r in good),
                "small_value_large_grad":sum(r["abs_k"]<=vtol and r["relative_grad"]>gtol for r in good),
                "unsupported_with_small_value":sum(r["abs_k"]<=vtol for r in rows if not r["gradient_supported"])})
    cosine_select=[r["cosine"] if r["cosine"] is not None else 1. if r["both_stationary"] else -1. for r in good]
    qs={name:quantiles(vals(name,rows), cfg["quantiles"]) for name in ["abs_k","relative_k","norm_exact","norm_approx",
              "norm_delta","grad_l2","grad_linf","relative_grad","cosine","loss_g_exacttarget","loss_g_approxtarget"]}
    for name in ("weight","min_gap","min_qr"):
        qs[name]=quantiles([v[name] for r in rows for v in r["endpoint"] if v[name] is not None],cfg["quantiles"])
    qs["entropy"]=quantiles([x for r in rows for x in r["entropy_endpoints_bits"]],cfg["quantiles"])
    return {"pairs":len(rows),"derivatives":len(good),"undefined_cosine":sum(x["cosine"] is None for x in good),
            "both_stationary":sum(x["both_stationary"] for x in good),"one_stationary":sum(x["one_stationary"] for x in good),
            "small_exact_k":sum(abs(x["exact_k"])<=cfg["value_floor"] for x in rows),
            "q":qs,"selection_cos_p05":float(np.quantile(cosine_select,.05)) if good else None,"joint":couples}


def loss_grad_snapshot(student,teacher):
    if not student["gradient_supported"]:
        return
    # g_approx = g_exact + e. These dot products reconstruct the native gradient difference
    # stably, including near-equal exact-route outputs. The teacher kernel is detached.
    target=teacher["exact_k"]
    b=np.clip(student["exact_k"]-target,-1.,1.)
    for field,t in [("loss_g_exacttarget",target),("loss_g_approxtarget",teacher["k"])]:
        a=np.clip(student["k"]-t,-1.,1.)
        square=((a-b)*student["norm_exact"])**2+(a*student["grad_l2"])**2+2*(a-b)*a*student["exact_dot_error"]
        student[field]=float(np.sqrt(max(0.,square)))
