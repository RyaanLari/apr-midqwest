"""Exact R2 transfer routing within the immutable native language objective."""

from contextlib import contextmanager
from dataclasses import replace
import math
from types import SimpleNamespace
import time

FAMILY = "dense_fidelity_r2"


def need(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def backend(native, analytic):
    relation = native.relations
    original = relation._values
    calls = []
    def transfer(rows,pairs,family,calibration,role,losses,qubits):
        need(family==FAMILY and qubits==4,"Unexpected native family entered the exact R2 backend.")
        calls.append({"role":role,"pair_occurrences":len(pairs),"input_dtype":str(rows.dtype),
                      "device":str(rows.device)})
        return analytic.pair_values(rows,pairs,analytic.KernelSpec(qubits,2,"fidelity")).values
    relation._values = transfer
    try:
        yield calls
    finally:
        relation._values = original


def transfer_parity(base,native,analytic,dense,s,t,pairs):
    torch=base.torch
    rows=[]
    for dtype, value_tol, grad_tol in ((torch.float64,1e-11,1e-11),(torch.float32,3e-6,3e-7)):
        sx,tx=s.detach().to(dtype).requires_grad_(True),t.detach().to(dtype).requires_grad_(True)
        weights=torch.linspace(-.7,.9,len(pairs),dtype=dtype,device=s.device)
        terms=[]
        for module in (dense,analytic):
            spec=module.KernelSpec(4,2,"fidelity")
            sv=module.pair_values(native.relations.prepare_rows(sx),pairs,spec).values
            tv=module.pair_values(native.relations.prepare_rows(tx.detach()),pairs,spec).values
            signed=torch.autograd.grad(sv,sx,grad_outputs=weights,retain_graph=True)[0]
            loss=torch.nn.functional.huber_loss(sv,tv,reduction="mean",delta=1.0)
            hvp,tg=torch.autograd.grad(loss,(sx,tx),allow_unused=True)
            need(tg is None and not tv.requires_grad,"Frozen R2 teacher target acquired a gradient.")
            terms.append((sv.detach(),tv.detach(),signed,loss.detach(),hvp))
        d=[float((a-b).abs().max()) for a,b in zip(*terms,strict=True)]
        live=float(terms[0][2].abs().max())
        need(all(math.isfinite(v) for v in d) and live>0 and
             max(d[0],d[1],d[3])<=value_tol and max(d[2],d[4])<=grad_tol,
             f"Actual exact transfer versus dense R2 parity differs at {dtype}: {d}.")
        rows.append({"dtype":str(dtype),"max_student_value_error":d[0],"max_teacher_value_error":d[1],
                     "max_signed_input_vjp_error":d[2],"abs_huber_error":d[3],"max_huber_input_vjp_error":d[4],
                     "nonzero_dense_signed_component_max":live,"pair_occurrences":len(pairs),
                     "value_tol":value_tol,"input_gradient_tol":grad_tol})
    return rows


def proxy(base,native,analytic):
    torch=base.torch
    def step(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
        device=next(student.parameters()).device
        torch.cuda.synchronize(device)
        baseline={"allocated":torch.cuda.memory_allocated(device),"reserved":torch.cuda.memory_reserved(device)}
        torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        with backend(native,analytic) as calls:
            result=native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration)
        torch.cuda.synchronize(device)
        trace=result["relation"]
        expected=["student","teacher"] if trace.get("pairs") else []
        need([row["role"] for row in calls]==expected and
             all(row["pair_occurrences"]==len(trace["pairs"]) for row in calls),
             "Native R2 student/teacher paths differ from the intended exact backend.")
        peak={"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)}
        return {**result,"synchronized_complete_step_wall_s":time.perf_counter()-start,
                "exact_r2_transfer_calls":calls,
                "gpu_memory":{"baseline_bytes":baseline,"peak_bytes":peak,
                              "peak_delta_bytes":{k:peak[k]-baseline[k] for k in baseline}}}
    return SimpleNamespace(train_update=step,evaluate=native.evaluate)


def calibrate(base,native,analytic,dense,utility,mini_adapter,plan,bundle,guard,save_anchor):
    torch=base.torch
    reg,_,teacher,cfg,device,batches,tape,_,slots=bundle
    spec=reg["native_training"]["language"]
    need((spec["logical_rows"],spec["microbatch_rows"],spec["dropout"])==(4,1,0),
         "The registered native objective uses logical B4, first physical B1, and zero dropout.")
    student=base.initialized_student(reg["study_id"],utility.SEED,cfg,device)
    initial=base.model_digest(student)
    need(initial==utility.EXPECTED_INIT,"Different calibration initialization.")
    torch.manual_seed(plan["paired_stochastic_streams"]["dropout"])
    parameters=tuple(student.parameters())
    reference=slots["candidate_trig_r1"]
    candidate=replace(reference,family=FAMILY)
    records=[]
    parity=None
    started=time.perf_counter()
    for index,batch in enumerate(batches,1):
        positions,edges,_=mini_adapter.identity(native,batch[0])
        if len(positions)<2 or not edges:
            continue
        guard()
        stamp=time.perf_counter()
        ids,attention,_=base.collate(batch[:1],cfg.eos_token_id,device)
        with native._autocast(device):
            hs=native._hidden(student,ids,attention)
            with torch.no_grad():
                ht=native._hidden(teacher,ids,attention)
        if parity is None:
            sb,tb,_=native._banks(hs,ht,batch[0])
            edges_tensor=torch.tensor(edges,dtype=torch.long,device=device)
            parity=transfer_parity(base,native,analytic,dense,sb.values,tb.values,edges_tensor)
        r1,semantic1=native._semantic_terms(hs,ht,batch[0],reference,spec,reg["losses"],{})
        with backend(native,analytic) as observed:
            r2,semantic2=native._semantic_terms(hs,ht,batch[0],candidate,spec,reg["losses"],{})
        need(semantic1==semantic2 and [call["role"] for call in observed]==["student","teacher"],
             "Calibration R1/R2 semantic alignment or exact backend identity differs.")
        scaled=r1["relation"]*4
        raw=r2["relation"]
        g1=mini_adapter.grad_l2(torch,scaled,parameters,True)
        g2=mini_adapter.grad_l2(torch,raw,parameters,False)
        need(g1>0 and g2>0 and all(p.grad is None for p in teacher.parameters()),
             "Term-only fit gradients must be finite and nonzero with a detached teacher.")
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        record={"batch_one_based":index,"r1_lambda4_grad_l2":g1,"unweighted_r2_grad_l2":g2,
                "weighted_r1_term":float(scaled.detach()),"unweighted_r2_term":float(raw.detach()),
                "native_ordered_semantics":semantic1,"batch_input_sha256":base.digest(tape[index-1]),
                "actual_owned_fit_targets":sum(w.owned for w in batch),"wall_s":time.perf_counter()-stamp}
        records.append(record)
        save_anchor(record)
        del hs,ht,r1,r2,scaled,raw
        if len(records)==4:
            break
    need(len(records)==4,"Expected exactly four eligible fit-only calibration anchors.")
    numerator=math.hypot(*(r["r1_lambda4_grad_l2"] for r in records))
    denominator=math.hypot(*(r["unweighted_r2_grad_l2"] for r in records))
    coefficient=numerator/denominator
    ratio=coefficient*denominator/numerator
    typed=float(torch.tensor(coefficient,dtype=torch.float32))
    need(math.isfinite(coefficient) and math.isfinite(typed) and typed>0 and abs(ratio-1)<=1e-12 and
         base.model_digest(student)==initial,"Calibration changed weights or the coefficient is outside finite FP32.")
    return {"coefficient":coefficient,"coefficient_as_native_float32":typed,"matched_ratio":ratio,
            "matched_ratio_fp32_coefficient":typed*denominator/numerator,"pooled_weighted_r1_grad_l2":numerator,
            "pooled_unweighted_r2_grad_l2":denominator,"gradient_scope":"all unique initialized student parameters",
            "parity_at_first_anchor":parity,"anchors":records,"initialization_sha256":initial,
            "optimizer_updates":0,"development_scores":0,"calibration_wall_s":time.perf_counter()-started}
