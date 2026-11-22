"""Native GPT-2 native-forward capture and fit-only MiniLM gradient calibration."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import math
from types import SimpleNamespace
import time


def need(ok, problem):
    if not ok:
        raise ValueError(problem)


@contextmanager
def tap(student, teacher):
    projections = {}
    with ExitStack() as stack:
        for role,model,width in (("student",student,384),("teacher",teacher,768)):
            def handle(_module, _inputs, output, role=role, width=width):
                if role not in projections:
                    need(output.ndim==3 and output.shape[-1]==3*width,
                         f"{role} final GPT-2 c_attn fused QKV width differs.")
                    projections[role]=output[:1] if role=="student" else output[:1].detach()
            hook=model.transformer.h[-1].attn.c_attn.register_forward_hook(handle)
            stack.callback(hook.remove)
        yield projections


def identity(native, window):
    positions=native._eligible_positions(window)
    sample=f"{window.epoch}/{window.document_id}/{window.start}-{window.end}"
    keys=[asdict(native.features.TokenKey(sample,window.document_id,window.start+p,window.ids[p])) for p in positions]
    pairs=[(i,j) for i,j in ((0,1),(1,2),(0,1),(2,3)) if j<len(keys)]
    return positions,pairs,keys


def mini_loss(native, objective, window, projections):
    positions,pairs,keys=identity(native,window)
    declared=objective.window_anchors_and_pairs(window)
    need((tuple(declared[0]),tuple(tuple(p) for p in declared[1]))==(tuple(positions),tuple(pairs)),
         "The objective's sparse anchor and duplicate-pair identities differ from native utility.")
    need(set(projections)=={"student","teacher"} and projections["student"].requires_grad
         and not projections["teacher"].requires_grad,"Expected live actual student QKV and detached actual teacher QKV.")
    raw=(objective.causal_qkv_relation(projections["student"],projections["teacher"],positions,pairs)
         if pairs else projections["student"][0,0,0].float()*0)
    log={"keys":keys,"pairs":pairs,"routes":["QQ","KK","VV"],"common_relation_heads":12,
         "query_occurrences":[max(i,j) for i,j in pairs],"tap":"transformer.h[-1].attn.c_attn",
         "student_qkv_shape":list(projections["student"].shape),"teacher_qkv_shape":list(projections["teacher"].shape)}
    return raw,log


@contextmanager
def patch_semantics(native, objective, projections):
    original=native._semantic_terms
    calls=[]
    def replacement(_hs,_ht,window,_trial,_spec,_definitions,_calibration):
        need(not calls,"More than one MiniLM relation invocation in the native logical update.")
        raw,log=mini_loss(native,objective,window,projections)
        calls.append(log)
        return {"relation":raw},log
    native._semantic_terms=replacement
    try:
        yield calls
    finally:
        native._semantic_terms=original


def proxy(base,native,objective):
    torch=base.torch
    def step(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
        device=next(student.parameters()).device
        cuda=device.type=="cuda"
        if cuda:
            torch.cuda.synchronize(device)
            baseline={"allocated":torch.cuda.memory_allocated(device),"reserved":torch.cuda.memory_reserved(device)}
            torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        with tap(student,teacher) as projections, patch_semantics(native,objective,projections) as calls:
            result=native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration)
        need(len(calls)==1 and result["relation"] is not None and result["optimizer_applied"],
             "The named MiniLM native complete update was not applied.")
        if cuda:
            torch.cuda.synchronize(device)
            peak={"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)}
            result["gpu_memory"]={"baseline_bytes":baseline,"peak_bytes":peak,
                                  "peak_delta_bytes":{k:peak[k]-baseline[k] for k in baseline}}
        result["synchronized_complete_step_wall_s"]=time.perf_counter()-start
        return result
    return SimpleNamespace(train_update=step,evaluate=native.evaluate)


def grad_l2(torch, scalar, parameters, retain_graph):
    grads=torch.autograd.grad(scalar,parameters,retain_graph=retain_graph,allow_unused=True)
    values=[float(g.detach().double().norm()) for g in grads if g is not None]
    need(values and all(math.isfinite(v) for v in values),"The parameter-gradient diagnostic is invalid.")
    return math.sqrt(math.fsum(v*v for v in values))


def calibrate(base,native,objective,utility,plan,bundle,budget_guard,receipt):
    torch=base.torch
    reg,_,teacher,cfg,device,batches,tape,_,slots=bundle
    spec=reg["native_training"]["language"]
    need((spec["logical_rows"],spec["microbatch_rows"],spec["dropout"])==(4,1,0),
         "The immutable native B4 needs first-row microbatch size one and zero dropout.")
    student=base.initialized_student(reg["study_id"],utility.SEED,cfg,device)
    initial=base.model_digest(student)
    need(initial==utility.EXPECTED_INIT,"The materialized calibration initialization differs.")
    torch.manual_seed(plan["paired_stochastic_streams"]["dropout"])
    parameters=tuple(student.parameters())
    result=[]
    cuda=device.type=="cuda"
    begin=time.perf_counter()
    for i,batch in enumerate(batches,1):
        positions,edges,_=identity(native,batch[0])
        if len(positions)<2 or not edges:
            continue
        budget_guard()
        start=time.perf_counter()
        ids,attention,_=base.collate(batch[:spec["microbatch_rows"]],cfg.eos_token_id,device)
        with tap(student,teacher) as projections, native._autocast(device):
            hs=native._hidden(student,ids,attention)
            with torch.no_grad():
                ht=native._hidden(teacher,ids,attention)
        qr,_=native._semantic_terms(hs,ht,batch[0],slots["candidate_trig_r1"],
                                    reg["native_training"]["language"],reg["losses"],{})
        with patch_semantics(native,objective,projections) as calls:
            terms,trace=native._semantic_terms(hs,ht,batch[0],slots["candidate_trig_r1"],spec,reg["losses"],{})
        need(len(calls)==1 and "relation" in terms,"Expected one live native MiniLM semantic invocation.")
        mini=terms["relation"]
        qnorm=grad_l2(torch,4*qr["relation"],parameters,True)
        mnorm=grad_l2(torch,mini,parameters,False)
        if cuda:
            torch.cuda.synchronize(device)
        need(qnorm>0 and mnorm>0 and all(p.grad is None for p in teacher.parameters()),
             "Observed dormant parameter signal or teacher gradient.")
        row={"batch_one_based":i,"weighted_r1_grad_l2":qnorm,"raw_minilm_grad_l2":mnorm,
             "weighted_r1_term":float((4*qr["relation"]).detach()),"raw_minilm_term":float(mini.detach()),
             "actual_owned_fit_targets":sum(w.owned for w in batch),"batch_input_sha256":base.digest(tape[i-1]),
             "physical_microbatch_rows":spec["microbatch_rows"],"native_dropout":spec["dropout"],
             "wall_s":time.perf_counter()-start,"relation_identity":trace}
        receipt(row)
        result.append(row)
        del hs,ht,qr,mini,projections
        if len(result)==4:
            break
    need(len(result)==4,"Could not materialize the fixed four eligible batches.")
    coefficient=objective.joint_gradient_calibration(result)
    target_sq=math.fsum(x["weighted_r1_grad_l2"]**2 for x in result)
    actual_sq=math.fsum(x["raw_minilm_grad_l2"]**2 for x in result)
    ratio=coefficient*math.sqrt(actual_sq/target_sq)
    need(math.isfinite(coefficient) and coefficient>0 and abs(ratio-1)<=1e-12,
         "The locked coefficient did not match joint term-only gradient strength.")
    need(base.model_digest(student)==initial,"The fit-only calibration changed parameters.")
    return {"coefficient":float(coefficient),"achieved_joint_weighted_minilm_to_r1_ratio":ratio,
            "parameter_scope":"all unique student parameters; combine squared L2 norms across four full B4s",
            "raw_joint_minilm_grad_l2":math.sqrt(actual_sq),"weighted_r1_joint_grad_l2":math.sqrt(target_sq),
            "synchronized_calibration_wall_s":time.perf_counter()-begin,"anchors":result,
            "optimizer_updates":0,"development_scored":0,"init_sha256":initial,"dtype":str(next(student.parameters()).dtype)}
