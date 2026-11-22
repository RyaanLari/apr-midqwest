"""Retain the native student update while spreading its exact R1 terms over B4."""

from contextlib import contextmanager
from dataclasses import replace
import math
import time
from types import SimpleNamespace

NATIVE_EDGES = ((0,1),(1,2),(0,1),(2,3))


def need(ok,message):
    if not ok:
        raise ValueError(message)


def edge_counts(native, windows):
    anchor_counts=[len(native._eligible_positions(w)) for w in windows]
    return [sum(j<n for _,j in NATIVE_EDGES) for n in anchor_counts]


@contextmanager
def intercept(native, teacher, student, windows, spec, definitions, trial, calibration):
    """Amend exactly the four native scalar objectives on their existing forwards."""
    original_hidden=native._hidden
    original_combine=native.baselines.combine_losses
    counts=edge_counts(native,windows)
    total=sum(counts)
    traces=[]
    seen={}
    def hidden(model, ids, attention):
        result=original_hidden(model,ids,attention)
        role="student" if model is student else "teacher" if model is teacher else None
        need(role is not None and role not in seen and result.shape[0]==1,
             "Unexpected role, duplicate forward, or non-native physical row in relation support.")
        seen[role]=result
        return result
    def combine(terms, coefficients):
        row=len(traces)
        need(row<len(windows) and set(seen)=={"student","teacher"} and
             set(terms)=={"task","output_kd"} and coefficients=={"task":.5,"output_kd":.5},
             "The native CE/KD microbatch semantics were changed.")
        w=windows[row]
        count=counts[row]
        trace={"physical_row":row,"document_id":w.document_id,"window_epoch":w.epoch,
               "window_start":w.start,"window_end":w.end,"first_owned":w.first_target,
               "owned_targets":w.owned,"occurrence_count":count,
               "logical_occurrence_count":total,"occurrence_weight":count/total if total else 0.0,
               "keys":[],"pairs":[],"raw_mean_huber":0.0}
        if count:
            semantic, identity=native._semantic_terms(seen["student"],seen["teacher"],w,trial,spec,definitions,calibration)
            need(set(semantic)=={"relation"} and len(identity["pairs"])==count and
                 tuple(identity["pairs"])==tuple((i,j) for i,j in NATIVE_EDGES if j<len(identity["keys"])) and
                 seen["student"].requires_grad and not seen["teacher"].requires_grad,
                 "The exact native R1 relation, teacher detachment, or pair identity diverged.")
            raw=semantic["relation"]
            trace.update(keys=identity["keys"],pairs=identity["pairs"],raw_mean_huber=float(raw.detach()))
            result=original_combine({**terms,"relation":raw},
                                    {**coefficients,"relation":trial.relation_coefficient*(count/total)})
        else:
            result=original_combine(terms,coefficients)
        traces.append(trace)
        seen.clear()
        return result
    native._hidden=hidden
    native.baselines.combine_losses=combine
    try:
        yield traces
        need(len(traces)==len(windows) and not seen,"One or more native physical rows bypassed the paired support.")
    finally:
        native._hidden=original_hidden
        native.baselines.combine_losses=original_combine


def train_update(native,teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
    if trial.relation_coefficient==0:
        return native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration)
    need(trial.family=="trig_r1" and (trial.beta,trial.temperature,trial.scale,trial.relation_coefficient)==(.5,2,1,4)
         and (len(windows),spec["microbatch_rows"],spec["logical_rows"],spec["n_qubits"])==(4,1,4,4)
         and definitions["huber_delta"]==1,"Only the fixed R1 λ4 utility recipe may extend window support.")
    base=replace(trial,relation_coefficient=0)
    with intercept(native,teacher,student,windows,spec,definitions,trial,calibration) as trace:
        result=native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,base,calibration)
    need(result["relation"] is None and result["valid_targets"]==sum(row["owned_targets"] for row in trace),
         "Native base update counted a relation twice or changed the token denominator.")
    occurrences=sum(row["occurrence_count"] for row in trace)
    weighted=math.fsum(row["raw_mean_huber"]*row["occurrence_weight"] for row in trace)
    return {**result,"relation":{"native_family":"trig_r1","coefficient":trial.relation_coefficient,
                                "total_occurrences":occurrences,"raw_pooled_mean_huber":weighted,
                                "weighted_pooled_huber":trial.relation_coefficient*weighted,
                                "rows":trace}}


def instrumented(base,native):
    torch=base.torch
    def step(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
        device=next(student.parameters()).device
        torch.cuda.synchronize(device)
        before={"allocated":torch.cuda.memory_allocated(device),"reserved":torch.cuda.memory_reserved(device)}
        torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        result=train_update(native,teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration)
        torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start
        peak={"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)}
        return {**result,"synchronized_complete_step_wall_s":elapsed,
                "gpu_memory":{"baseline_bytes":before,"peak_bytes":peak,
                              "peak_delta_bytes":{k:peak[k]-before[k] for k in before}}}
    return SimpleNamespace(train_update=step,evaluate=native.evaluate)
