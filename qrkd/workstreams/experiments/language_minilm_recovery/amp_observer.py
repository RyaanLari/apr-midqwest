"""Observe the original native GradScaler and AdamW without changing their update."""

from contextlib import contextmanager
import hashlib
import math
import time

VOLATILE_VALUES = {"gpu_memory","synchronized_complete_step_wall_s"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def signature(torch, model, optimizer):
    counters=[]
    versions=[]
    for p in model.parameters():
        state=optimizer.state.get(p)
        if not state:
            counters.append(0)
            versions.append((p._version,))
            continue
        step=float(state["step"])
        need(math.isfinite(step) and step.is_integer(),"Native Adam counter is invalid.")
        counters.append(int(step))
        versions.append((p._version,state["exp_avg"]._version,state["exp_avg_sq"]._version,state["step"]._version))
    return counters,versions


def tensor_bytes(tensor):
    v=tensor.detach().cpu().contiguous()
    return str(v.dtype),tuple(v.shape),v.numpy().tobytes()


def optimizer_sha(torch, optimizer):
    digest=hashlib.sha256()
    for ident, values in sorted(optimizer.state_dict()["state"].items()):
        for key,item in sorted(values.items()):
            if torch.is_tensor(item):
                dtype,shape,raw=tensor_bytes(item)
                digest.update(f"{ident}/{key}/{dtype}/{shape}\n".encode())
                digest.update(raw)
            else:
                digest.update(f"{ident}/{key}/{item!r}\n".encode())
    return digest.hexdigest()


def rng_state(torch,device):
    return torch.get_rng_state(),torch.cuda.get_rng_state(device) if device.type=="cuda" else None


def restore_rng(torch,device,states):
    torch.set_rng_state(states[0])
    if states[1] is not None:
        torch.cuda.set_rng_state(states[1],device)


def rng_hashes(states):
    return {"cpu":hashlib.sha256(tensor_bytes(states[0])[2]).hexdigest(),
            "cuda":hashlib.sha256(tensor_bytes(states[1])[2]).hexdigest() if states[1] is not None else None}


@contextmanager
def observe_scaler(scaler, optimizer, model, logical_step):
    """Observe pre-unscale, native found_inf, and actual optimizer callback count."""
    seen={"optimizer_step_calls":0,"scaled_qkv_gradient_finite":None,"amp_found_inf":[],"unscaled_qkv_gradient_finite":None}
    qkv=model.transformer.h[-1].attn.c_attn.weight
    original_step, original_update=scaler.step,scaler.update
    handle=optimizer.register_step_post_hook(lambda *_:seen.__setitem__("optimizer_step_calls",seen["optimizer_step_calls"]+1))
    def step(opt,*args,**kwargs):
        need(opt is optimizer,"Native GradScaler intercepted a different optimizer.")
        if logical_step==46:
            seen["scaled_qkv_gradient_finite"]=bool(qkv.grad is not None and qkv.grad.isfinite().all())
            seen["scaled_inf_parameters"]=[n for n,p in model.named_parameters() if p.grad is not None and
                                           not bool(p.grad.isfinite().all())]
        value=original_step(opt,*args,**kwargs)
        if logical_step==46:
            seen["unscaled_qkv_gradient_finite"]=bool(qkv.grad is not None and qkv.grad.isfinite().all())
            seen["unscaled_inf_parameters"]=[n for n,p in model.named_parameters() if p.grad is not None and
                                             not bool(p.grad.isfinite().all())]
        return value
    def update(*args,**kwargs):
        state=scaler._per_optimizer_states.get(id(optimizer),{})
        found=state.get("found_inf_per_device",{})
        seen["amp_found_inf"]=sorted((str(device),float(value)) for device,value in found.items())
        return original_update(*args,**kwargs)
    scaler.step,scaler.update=step,update
    try:
        yield seen
    finally:
        handle.remove()
        scaler.step,scaler.update=original_step,original_update


def monitored_native(base,native,adapter,objective,teacher,student,opt,scaler,windows,pad,reg,trial,logical_step):
    torch=base.torch
    device=next(student.parameters()).device
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        baseline={"allocated":torch.cuda.memory_allocated(device),"reserved":torch.cuda.memory_reserved(device)}
        torch.cuda.reset_peak_memory_stats(device)
    begin=time.perf_counter()
    before=signature(torch,student,opt)
    amp0=scaler.state_dict().copy()
    rng0=rng_state(torch,device)
    detailed=None
    if logical_step==46:
        detailed={"model_sha256_before":base.model_digest(student),"adam_state_sha256_before":optimizer_sha(torch,opt),
                  "rng_before":rng_hashes(rng0)}
    with adapter.tap(student,teacher) as projections, adapter.patch_semantics(native,objective,projections) as calls:
        with observe_scaler(scaler,opt,student,logical_step) as signals:
            values=native.train_update(teacher,student,opt,scaler,windows,pad,
                                       reg["native_training"]["language"],reg["losses"],trial,{})
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        peak={"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)}
        values["gpu_memory"]={"baseline_bytes":baseline,"peak_bytes":peak,
                              "peak_delta_bytes":{k:peak[k]-baseline[k] for k in baseline}}
    values["synchronized_complete_step_wall_s"]=time.perf_counter()-begin
    after=signature(torch,student,opt)
    amp1=scaler.state_dict().copy()
    report={"semantic_call_count":len(calls),"relation_receipt_present":values["relation"] is not None,
            "teacher_detached":not projections["teacher"].requires_grad,
            "student_qkv_has_graph":projections["student"].requires_grad,
            "adam_step_counters_before":before[0],"adam_step_counters_after":after[0],
            "amp_state_before":amp0,"amp_state_after":amp1,**signals}
    if detailed is not None:
        detailed.update(model_sha256_after=base.model_digest(student),adam_state_sha256_after=optimizer_sha(torch,opt),
                        rng_after_native_attempt=rng_hashes(rng_state(torch,device)))
        report.update(detailed)
    need(len(calls)==1 and values["relation"] is not None and
         all(p.grad is None for p in teacher.parameters()) and values["valid_targets"]==sum(w.owned for w in windows),
         "Unexpected native semantic, ownership, or frozen teacher result.")
    if values["optimizer_applied"] is True:
        need(report["optimizer_step_calls"]==1 and all(b==a+1 for a,b in zip(before[0],after[0],strict=True)) and
             not any(v!=0 for _,v in report["amp_found_inf"]), "Applied flag, native AMP and Adam step disagree.")
        outcome="applied"
    else:
        expected_scale=amp0["scale"]*amp0["backoff_factor"]
        need(report["optimizer_step_calls"]==0 and before==after and
             any(v>0 for _,v in report["amp_found_inf"]) and amp1["scale"]==expected_scale<amp0["scale"],
             "An unverified lost update cannot be replayed.")
        if detailed is not None:
            need(detailed["model_sha256_before"]==detailed["model_sha256_after"] and
                 detailed["adam_state_sha256_before"]==detailed["adam_state_sha256_after"],
                 "Overflow unexpectedly changed model or Adam tensors.")
        restore_rng(torch,device,rng0)
        if detailed is not None:
            report["rng_restored_after_verified_skip"]=rng_hashes(rng_state(torch,device))==detailed["rng_before"]
        outcome="amp_skip"
    report["outcome"]=outcome
    return values,report


def scientific(values):
    return {key:item for key,item in values.items() if key not in VOLATILE_VALUES}
