"""Measure native gradient paths and disposable AdamW successors without fitting."""

from contextlib import nullcontext
from dataclasses import replace
import math
from unittest.mock import patch

import torch


def need(ok,message):
    if not ok:
        raise ValueError(message)


def grads_for(parameters):
    return tuple(None if p.grad is None else p.grad.detach() for p in parameters)


def finite_summary(grads):
    active=[g for g in grads if g is not None]
    flags=torch.stack([torch.isfinite(g).all() for g in active]).cpu().tolist() if active else []
    return {"tensors_with_grad":len(active),"finite_tensors":sum(flags),"finite":all(flags)}


class UnscaleOnly:
    """Delegate native scaling and overflow detection, intercept all model updates."""

    def __init__(self,device,state,parameters):
        self.scaler=torch.amp.GradScaler(device.type,enabled=True)
        self.scaler.load_state_dict(state)
        self.before_scale=self.scaler.state_dict()
        self.params=parameters
        self.stops=0
        self.scaled=None
        self.unscaled=None
        self.found_inf=None

    def get_scale(self):
        return self.scaler.get_scale()

    def is_enabled(self):
        return self.scaler.is_enabled()

    def scale(self,loss):
        return self.scaler.scale(loss)

    def step(self,optimizer):
        need(self.stops==0,"Native route reached more than one backward terminal.")
        self.stops+=1
        self.scaled=finite_summary(grads_for(self.params))
        self.scaler.unscale_(optimizer)
        found=self.scaler._per_optimizer_states[id(optimizer)]["found_inf_per_device"]
        self.found_inf={str(device):float(value) for device,value in found.items()}
        self.unscaled=finite_summary(grads_for(self.params))
        need(self.found_inf and all(math.isfinite(value) and value>=0 for value in self.found_inf.values()),
             "Actual native found-inf metadata is missing.")

    def update(self):
        need(self.stops==1 and self.found_inf is not None,"Native GradScaler did not reach its update boundary.")
        self.scaler.update()

    def receipt(self):
        skipped=any(self.found_inf.values())
        after=self.scaler.state_dict()
        old=self.before_scale["scale"]
        need(self.scaled["finite"]==self.unscaled["finite"]==(not skipped)
             and (after["scale"]==old*self.before_scale["backoff_factor"] if skipped else after["scale"]>=old),
             "Observed scaled/unscaled gradients and scaler's decision disagree.")
        return {"scaled":self.scaled,"unscaled":self.unscaled,"found_inf_per_device":self.found_inf,
                "native_scale_before":self.before_scale,"disposable_scale_after":after,
                "would_apply":not skipped,"actual_optimizer_step_calls":0}


def route(teacher,student,optimizer,scaler_state,observer,source_rng,native,treatment,objective,
          parameters,batch,pad,reg,trial,auxiliary):
    device=parameters[0].device
    observer.restore_rng(torch,device,source_rng)
    monitor=UnscaleOnly(device,scaler_state,parameters)
    terms=[]
    original=objective.semantic_terms
    def capture(n,hs,ht,window):
        values,semantic=original(n,hs,ht,window)
        r=values.get("relation")
        # Record the isolated term in the same invocation, using the same graph and AMP scale.
        if r is None:
            terms.append((None,)*len(parameters))
        else:
            scaled=torch.autograd.grad(monitor.scale(trial.relation_coefficient*r),parameters,
                                       retain_graph=True,allow_unused=True)
            inverse=1.0/monitor.get_scale()
            terms.append(tuple(None if g is None else g.detach().mul_(inverse) for g in scaled))
        return values,semantic
    before=observer.signature(torch,student,optimizer)
    optimizer_steps=[]
    def reject_step(*_):
        raise RuntimeError("Gradient-only replay cannot attempt an optimizer step.")
    with patch.object(optimizer,"step",reject_step):
        hook=optimizer.register_step_post_hook(lambda *_:optimizer_steps.append(1))
        try:
            with patch.object(objective,"semantic_terms",capture) if auxiliary else nullcontext():
                result=(treatment if auxiliary else native).train_update(
                    teacher,student,optimizer,monitor,batch,pad,reg["native_training"]["language"],
                    reg["losses"],trial,{})
        finally:
            hook.remove()
    need(not optimizer_steps and observer.signature(torch,student,optimizer)==before
         and not teacher.training and all(p.grad is None and not p.requires_grad for p in teacher.parameters()),
         "Replay unexpectedly mutated an optimizer, student model, or frozen teacher.")
    diagnosed=monitor.receipt()
    need(result.pop("optimizer_applied")==diagnosed["would_apply"],
         "Native returned flag disagrees with actual scaler telemetry.")
    need(len(terms)==int(auxiliary),"Native first-window row-L2 route was omitted or repeated.")
    return grads_for(parameters),terms[0] if terms else None,result,diagnosed,observer.rng_state(torch,device)


def native_successor_displacements(parameters,optimizer,gradients,apply):
    """Run PyTorch AdamW on detached clones and return rounded parameter displacements."""
    if not apply:
        return tuple(None for _ in parameters)
    from torch.optim._functional import adamw
    grads=dict(zip((id(p) for p in parameters),gradients,strict=True))
    output={}
    for group in optimizer.param_groups:
        need(group["decoupled_weight_decay"] is True and not group["differentiable"],
             "Checkpoint optimizer differs from registered non-differentiable AdamW.")
        current=[p for p in group["params"] if grads[id(p)] is not None]
        if not current:
            continue
        params=[p.detach().clone(memory_format=torch.preserve_format) for p in current]
        moments=[optimizer.state.get(p) for p in current]
        first=[s["exp_avg"].clone() if s else torch.zeros_like(p) for p,s in zip(current,moments)]
        second=[s["exp_avg_sq"].clone() if s else torch.zeros_like(p) for p,s in zip(current,moments)]
        maximum=[s["max_exp_avg_sq"].clone() if s else torch.zeros_like(p) for p,s in zip(current,moments)] if group["amsgrad"] else []
        counters=[s["step"].clone() if s else torch.zeros((),dtype=torch.float32,
            device=p.device if group["capturable"] or group["fused"] else "cpu") for p,s in zip(current,moments)]
        beta1,beta2=group["betas"]
        adamw(params,[grads[id(p)] for p in current],first,second,maximum,counters,
              foreach=group["foreach"],capturable=group["capturable"],differentiable=False,fused=group["fused"],
              amsgrad=group["amsgrad"],beta1=beta1,beta2=beta2,lr=group["lr"],weight_decay=group["weight_decay"],
              eps=group["eps"],maximize=group["maximize"])
        output.update((id(p),value.double().sub_(p.detach().double())) for p,value in zip(current,params))
    return tuple(output.get(id(p)) for p in parameters)


def _float_or_zero(value,ref):
    return value.double().flatten() if value is not None else torch.zeros(ref.numel(),device=ref.device,dtype=torch.float64)


def layer_grams(named,first,second,aux=None):
    """Float64 Gram/residual from live gradients; one unique trainable tied tensor."""
    parts=[]
    counts={}
    for i,((name,p),g0,g1) in enumerate(zip(named,first,second,strict=True)):
        module=name.rpartition(".")[0]
        counts[module]=counts.get(module,0)+p.numel()
        g0,g1=(_float_or_zero(x,p) for x in (g0,g1))
        delta=g1-g0
        stats=[g0.square().sum(),g1.square().sum(),torch.dot(g0,g1),delta.square().sum()]
        if aux is not None:
            a=_float_or_zero(aux[i],p)
            nearest=(g0+a).to(p.dtype).double()
            stats.extend([a.square().sum(),torch.dot(g0,a),(delta-a).square().sum(),
                          ((a!=0)&(g0==g1)).sum().double(),((a!=0)&(g0==nearest)).sum().double(),
                          (a!=0).sum().double()])
        if name.startswith("transformer.h.") and module.count(".")>2:
            block = ".".join(name.split(".")[:3])
            counts[block]=counts.get(block,0)+p.numel()
        else:
            block = None
        parts.append((module,block,torch.stack(stats)))
    array=torch.stack([values for _,_,values in parts]).cpu().tolist()
    by_layer={}
    for (module,block,_),row in zip(parts,array,strict=True):
        by_layer.setdefault(module,[]).append(row)
        if block is not None:
            by_layer.setdefault(block,[]).append(row)
    by_layer["all_unique_parameters"]=array
    counts["all_unique_parameters"]=sum(p.numel() for _,p in named)
    def report(group,size):
        q=[math.fsum(col) for col in zip(*group)]
        a,b,d=(math.sqrt(q[j]) for j in (0,1,3))
        def cosine(value,den_a,den_b):
            return max(-1.,min(1.,value/(den_a*den_b))) if den_a and den_b else None
        out={"parameters":size,"ordinary_l2":a,"combined_l2":b,"combined_minus_ordinary_l2":d,
             "combined_relative_change":d/a if a else None,"ordinary_combined_cosine":cosine(q[2],a,b)}
        if aux is not None:
            c=math.sqrt(q[4])
            out.update(weighted_relation_l2=c,weighted_relation_to_ordinary=c/a if a else None,
                       ordinary_relation_cosine=cosine(q[5],a,c),direct_minus_composed_l2=math.sqrt(q[6]),
                       f64_composed_gradient_l2=math.sqrt(max(0,q[0]+2*q[5]+q[4])),
                       nonzero_relation_coords=int(q[9]),combined_equals_ordinary_on_relation_coords=int(q[7]),
                       f32_composed_equals_ordinary_on_relation_coords=int(q[8]))
        return out
    return {label:report(group,counts[label]) for label,group in by_layer.items()}


def paired_probe(base,observer,native,treatment,objective,teacher,student,optimizer,amp,source_rng,
                 batch,cfg,reg,kd,expected):
    device=next(student.parameters()).device
    caller=observer.rng_state(torch,device)
    named=list(student.named_parameters())
    params=[p for _,p in named]
    need(all(p.grad is None for p in params),"Read-only replay requires unset training gradients.")
    try:
        args=(teacher,student,optimizer,amp,observer,source_rng,native,treatment,objective,params,batch,cfg.eos_token_id,reg)
        g0,_,v0,a0,rng0=route(*args,kd,False)
        r1=replace(kd,family="trig_r1",slot=0,relation_coefficient=.025,scale=1.)
        g1,aux,v1,a1,rng1=route(*args,r1,True)
        keys={k:v1["relation"][k] for k in ("keys","pairs","triples")}
        need(v0["relation"] is None and base.digest(keys)==expected["relation_sha256"]
             and len(keys["pairs"])==expected["pair_occurrences"]
             and v0["valid_targets"]==v1["valid_targets"]==expected["owned_targets"]
             and all(v0[k]==v1[k] for k in ("task_ce_sum","kd_sum"))
             and observer.rng_hashes(rng0)==observer.rng_hashes(rng1),
             "Paired base loss, RNG, native sparse support, or fitting ownership changed.")
        finite_rel=finite_summary(aux)
        finite_rel["disconnected_parameters"]=[name for (name,_),g in zip(named,aux,strict=True) if g is None]
        metrics=layer_grams(named,g0,g1,aux if finite_rel["finite"] else None) if a0["would_apply"] and a1["would_apply"] else None
        need(a0["unscaled"]["tensors_with_grad"]==a1["unscaled"]["tensors_with_grad"]==len(named),
             "Native CE/KD graph did not reach all unique student tensors.")
        d0=native_successor_displacements(params,optimizer,g0,a0["would_apply"])
        d1=native_successor_displacements(params,optimizer,g1,a1["would_apply"])
        displacement=layer_grams(named,d0,d1)
        return {"native_ordinary":v0,"native_combined":v1,"ordinary_amp":a0,"combined_amp":a1,
                "isolated_weighted_relation_amp_finite":finite_rel,"gradient_grams":metrics,
                "fp32_rounded_counterfactual_adamw_displacement_grams":displacement,
                "paired_rng_before":observer.rng_hashes(source_rng),"paired_rng_after_native":observer.rng_hashes(rng0)}
    finally:
        optimizer.zero_grad(set_to_none=True)
        observer.restore_rng(torch,device,caller)
