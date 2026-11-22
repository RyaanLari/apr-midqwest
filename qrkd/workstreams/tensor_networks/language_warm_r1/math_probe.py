"""Native FP32 fitting gradients and isolated AdamW counterfactuals on a warmed GPT-2."""
from collections import defaultdict
from math import fsum, isfinite, sqrt
from statistics import median
from types import SimpleNamespace

import torch


def require(ok,why):
    if not ok:
        raise ValueError(why)


def block(name):
    if name.startswith(("transformer.wte.","transformer.wpe.")):
        return "embeddings"
    if name.startswith("transformer.h."):
        return "block_"+name.split(".")[2]
    if name.startswith("transformer.ln_f."):
        return "final_layer_norm"
    raise ValueError(f"Unexpected native parameter {name}")


def geometry(terms):
    b,r,br=map(fsum,zip(*terms))
    require(all(isfinite(n) for n in (b,r,br)) and min(b,r)>=0,"Nonfinite gradient inner product")
    return {"ordinary_l2":sqrt(b),"relation_lambda4_l2":sqrt(r),"dot":br,
            "relation_to_ordinary":sqrt(r/b) if b>0 else None,"signed_cosine":br/sqrt(b*r) if min(b,r)>0 else None}


def gate(anchors):
    if len(anchors)!=4:
        return {"decision":"unassessable","reason":"four measured anchors required"}
    ratio=[r["full"]["relation_to_ordinary"] for r in anchors]
    cs=[r["full"]["signed_cosine"] for r in anchors]
    if any(x is None or not isfinite(x) for x in ratio+cs) or min(ratio)<=0:
        return {"decision":"unassessable","reason":"one or more undefined or nonfinite gradients"}
    med=median(ratio);positive=sum(x>0 for x in cs)
    return {"decision":"eligible_for_separate_paired_suffix_ticket" if .01<=med<=.1 and positive>=3
            else "stop_at_fitting_only","median_ratio":med,"positive_cosines":positive,"ratios":ratio,"cosines":cs}


def next_delta(p,g,m,v,step,settings):
    """Single-tensor AdamW, next FP32 parameters on scratch clones. Return delta as FP64."""
    lr,wd=settings["lr"],settings["weight_decay"]
    b1,b2=settings["betas"]
    after=p.clone().mul_(1-lr*wd)
    next_m=m.clone().lerp_(g,1-b1)
    next_v=v.clone().mul_(b2).addcmul_(g,g,value=1-b2)
    denom=next_v.sqrt().div_(sqrt(1-b2**(step+1))).add_(settings["eps"])
    after.addcdiv_(next_m,denom,value=-lr/(1-b1**(step+1)))
    return after.double()-p.double()


def summarize(named,base,relation,state,group):
    blocks=defaultdict(list);step_terms=[]
    for (name,param),g,r,key in zip(named,base,relation,group["params"],strict=True):
        mem=state[key]
        mom,var=mem["exp_avg"],mem["exp_avg_sq"]
        n=int(mem["step"].item())
        require(n==127 and mom.shape==var.shape==param.shape,"Optimizer state slot or counter mismatch")
        require(mom.dtype==var.dtype==param.dtype==torch.float32,"Parameter/moment dtype changed")
        v=param.detach().reshape(-1);m=mom.reshape(-1);q=var.reshape(-1)
        og=None if g is None else g.detach().reshape(-1)
        rel=None if r is None else r.detach().reshape(-1)
        # Ordinary CE/KD reaches the whole native GPT-2, including the tied LM head.
        require(og is not None,"Ordinary full-vocabulary gradient missing for "+name)
        for lo in range(0,v.numel(),131072):
            cut=slice(lo,lo+131072);p=v[cut];b=og[cut]
            t=rel[cut] if rel is not None else torch.zeros_like(b)
            require(bool(torch.isfinite(m[cut]).all() and torch.isfinite(q[cut]).all() and (q[cut]>=0).all()),
                    "Invalid retained Adam moments")
            bg,rg=b.double(),t.double()
            blocks[block(name)].append(((bg@bg).item(),(rg@rg).item(),(bg@rg).item()))
            db=next_delta(p,b,m[cut],q[cut],n,group)
            dt=next_delta(p,b+t,m[cut],q[cut],n,group)
            difference=dt-db
            step_terms.append(((db@db).item(),(dt@dt).item(),(db@dt).item(),(difference@difference).item()))
    bd,td,bt,dd=map(fsum,zip(*step_terms))
    require(min(bd,td)>0 and all(isfinite(x) for x in (bd,td,bt,dd)),"Invalid hypothetical deltas")
    per={name:geometry(terms) for name,terms in blocks.items()}
    require(set(per)=={"embeddings","final_layer_norm",*("block_"+str(j) for j in range(6))},"Missing layer block")
    return {"full":geometry(sum(blocks.values(),[])),"layers":per,"simulated_AdamW_step_128":{
        "ordinary_step_l2":sqrt(bd),"combined_step_l2":sqrt(td),"step_difference_l2":sqrt(dd),
        "relative_difference":sqrt(dd/bd),"signed_cosine_between_steps":bt/sqrt(bd*td),
        "rounded_cpu_single_tensor_FP32":True,"native_real_model_optimizer_steps":0}}


def gradient_anchor(native,teacher,student,windows,spec,losses,pad,named,guard):
    params=tuple(p for _,p in named)
    ordinary=[None]*len(params);relation=None
    total=sum(w.owned for w in windows)
    counts=[];ceparts=[];kdparts=[];pairs=None;raw=None;keys=None
    for i,w in enumerate(windows):
        guard()
        ids,att,mask=native.collate([w],pad,torch.device("cpu"))
        require(att.all() and mask.sum().item()==w.owned and ids.tolist()==[list(w.ids)],"Causal inputs changed")
        positions=tuple(native._eligible_positions(w))
        require(all(mask[0,k].item() for k in positions),"Selected tap is not a causal owned predictor")
        hs=native._hidden(student,ids,att)
        with torch.no_grad():
            ht=native._hidden(teacher,ids,att)
        require(hs.dtype==ht.dtype==torch.float32 and hs.requires_grad and not ht.requires_grad,"Hidden role/precision changed")
        ce,kd=native.tiled_token_sums(student,teacher,hs,ht,ids,mask,tile=spec["head_tile_tokens"],temperature=2,kd=True)
        if i==0:
            trial=SimpleNamespace(family="trig_r1",temperature=2,beta=.5,scale=1,relation_coefficient=4)
            terms,plan=native._semantic_terms(hs,ht,w,trial,spec,losses,{})
            pairs=[list(p) for p in plan["pairs"]]
            expected=[[a,b] for a,b in ((0,1),(1,2),(0,1),(2,3)) if b<len(positions)]
            require(set(terms)=={"relation"} and pairs==expected and len(pairs)>0,"Empty or altered sparse R1 objective")
            keys=plan["keys"];raw=terms["relation"].detach().item()
            require(all(v["document_id"]==w.document_id and v["offset"]==w.start+k and v["token_id"]==w.ids[k]
                    for v,k in zip(keys,positions,strict=True)),"Token keys differ")
            relation=torch.autograd.grad(4*terms["relation"],params,retain_graph=True,allow_unused=True)
            del terms
        values=torch.autograd.grad(.5*(ce/total)+.5*(kd/total),params,allow_unused=True)
        for j,v in enumerate(values):
            if v is not None:
                if ordinary[j] is None:
                    ordinary[j]=v.detach()
                else:
                    ordinary[j].add_(v.detach())
        counts.append(w.owned);ceparts.append(ce.detach().item());kdparts.append(kd.detach().item())
        del hs,ht,ce,kd,values
    return ordinary,relation,{"owned_B1":counts,"owned_B4":total,"CE_sum":fsum(ceparts),
        "T2_scaled_KL_sum":fsum(kdparts),"ordinary_loss":.5*(fsum(ceparts)+fsum(kdparts))/total,
        "raw_R1_Huber":raw,"first_window_keys":keys,"first_window_pairs":pairs}
