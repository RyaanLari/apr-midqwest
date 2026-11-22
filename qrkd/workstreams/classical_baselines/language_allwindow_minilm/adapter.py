"""Occurrence-weighted all-window MiniLM for the native causal B1/B4 loop."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import math
from types import SimpleNamespace

import torch

FAMILY = "minilmv2_qkv_allwindows"
FIT_ANCHORS = (1,2,3,4)
NATIVE_EDGES = ((0,1),(1,2),(0,1),(2,3))


@dataclass(frozen=True)
class Row:
    document_id: str
    epoch: int
    start: int
    end: int
    first_owned: int
    owned_targets: int
    positions: tuple[int,...]
    token_ids: tuple[int,...]
    pairs: tuple[tuple[int,int],...]

    @property
    def count(self):
        return len(self.pairs)

    def record(self,total):
        return {**asdict(self),"occurrence_count":self.count,"logical_occurrences":total,
                "occurrence_weight":self.count/total if total else 0.0,
                "query_occurrences":[max(i,j) for i,j in self.pairs],
                "causal_key_counts":[max(i,j)+1 for i,j in self.pairs]}


def plan_windows(native,objective,windows):
    """Bind exactly four physical windows and their common ordered semantic support."""
    if len(windows) != 4:
        raise ValueError("Expected four native B1 windows per logical update")
    rows = []
    for win in windows:
        if not win.start < win.first_target < win.end or win.owned != win.end-win.first_target:
            raise ValueError("Invalid native shifted next-token ownership")
        pos = tuple(native._eligible_positions(win))
        pairs = tuple(edge for edge in NATIVE_EDGES if edge[1] < len(pos))
        if objective.window_anchors_and_pairs(win) != (pos,pairs):
            raise ValueError("QKV and expanded R1 predictor support diverge")
        if any(not win.first_target-win.start-1 <= p < len(win.ids)-1 for p in pos):
            raise ValueError("Relation anchor is outside the owned native predictor positions")
        rows.append(Row(win.document_id,win.epoch,win.start,win.end,win.first_target,win.owned,
                        pos,tuple(win.ids[p] for p in pos),pairs))
    return tuple(rows),sum(row.count for row in rows)


def _matched_capture(objective, model, forward, ids, attention):
    with objective.capture_final_qkv(model) as captured:
        hidden = forward(model,ids,attention)
    if len(captured) != 1 or captured[0].shape[:2] != ids.shape or hidden.shape[:2] != ids.shape:
        raise ValueError("Expected one native QKV projection from the actual B1 forward")
    return hidden,captured[0]


def _verify_projection_pair(student,teacher,row):
    length = row.end-row.start
    if student.shape != (1,length,1152) or teacher.shape != (1,length,2304):
        raise ValueError("QKV captures must belong to the same unpadded physical window")
    if not student.requires_grad or teacher.requires_grad:
        raise ValueError("Expected live student and detached teacher QKV")


def raw_row(objective,row,student_qkv,teacher_qkv):
    if not row.count:
        raise ValueError("Empty relation row has no categorical loss; omit its contribution")
    _verify_projection_pair(student_qkv,teacher_qkv,row)
    raw = objective.causal_qkv_relation(student_qkv,teacher_qkv,row.positions,row.pairs)
    if raw.ndim != 0 or not raw.requires_grad:
        raise ValueError("Expected a live scalar student relation KL")
    return raw


def _matches_ids(ids,attention,window):
    if ids.shape != (1,len(window.ids)) or attention.shape != ids.shape:
        raise ValueError("Expected native unpadded B1 sequence of the recorded length")
    expected = torch.tensor(window.ids,dtype=ids.dtype,device=ids.device)
    if not torch.equal(ids[0],expected) or not attention.bool().all().item():
        raise ValueError("Native physical row input or attention mask differs from its fit tape")


@contextmanager
def _intercept(native,objective,teacher,student,windows,rows,total,coefficient):
    original_hidden = native._hidden
    original_combine = native.baselines.combine_losses
    pending = {}
    records = []

    def hidden(model,ids,attention):
        index = len(records)
        if index >= len(rows):
            raise ValueError("Extra native forward beyond the logical update")
        role = "student" if model is student else "teacher" if model is teacher else None
        if role is None or role in pending:
            raise ValueError("Unexpected role or duplicate native physical forward")
        _matches_ids(ids,attention,windows[index])
        if rows[index].count:
            hidden_state,projection = _matched_capture(objective,model,original_hidden,ids,attention)
        else:
            hidden_state,projection = original_hidden(model,ids,attention),None
        pending[role] = projection
        return hidden_state

    def combine(terms,weights):
        i = len(records)
        if i >= len(rows) or set(pending) != {"student","teacher"}:
            raise ValueError("Missing role-aligned B1 forwards before objective composition")
        if set(terms) != {"task","output_kd"} or weights != {"task":.5,"output_kd":.5}:
            raise ValueError("Ordinary KD terms or weights changed before MiniLM composition")
        row = rows[i]
        record = {**row.record(total),"physical_row":i,"raw_mean_kl":0.0}
        if row.count:
            loss = raw_row(objective,row,pending["student"],pending["teacher"])
            trace_weight = coefficient*row.count/total
            record["raw_mean_kl"] = float(loss.detach())
            record["capture_dtypes"] = {role:str(projected.dtype) for role,projected in pending.items()}
            result = original_combine({**terms,"relation":loss},{**weights,"relation":trace_weight})
        else:
            result = original_combine(terms,weights)
        pending.clear()
        records.append(record)
        return result

    native._hidden = hidden
    native.baselines.combine_losses = combine
    try:
        yield records
        if len(records) != len(rows) or pending:
            raise ValueError("Native backward bypassed a recorded physical microbatch")
    finally:
        native._hidden = original_hidden
        native.baselines.combine_losses = original_combine


def _check_recipe(windows,spec,definitions,trial):
    if ((len(windows),spec["logical_rows"],spec["microbatch_rows"],spec["n_qubits"]) != (4,4,1,4)
            or (trial.temperature,trial.beta,trial.scale,definitions["huber_delta"]) != (2,.5,1,1)):
        raise ValueError("Expected the fixed native B4 / microbatch-one / T2 beta .5 recipe")


def train_update(native,objective,teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
    """Use native forwards, CE/KD, backward, optimizer, and scaler in their original order."""
    coefficient = trial.relation_coefficient
    if coefficient == 0:
        return native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration)
    if trial.family != FAMILY or not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Expected a positive finite coefficient for the all-window QKV arm")
    _check_recipe(windows,spec,definitions,trial)
    rows,total = plan_windows(native,objective,windows)
    base = replace(trial,family="ordinary_kd",relation_coefficient=0)
    with _intercept(native,objective,teacher,student,windows,rows,total,coefficient) as records:
        result = native.train_update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,base,calibration)
    if result["relation"] is not None or result["valid_targets"] != sum(row.owned_targets for row in rows):
        raise ValueError("The native update counted an extra loss or changed target ownership")
    raw = math.fsum(row["raw_mean_kl"]*row["occurrence_weight"] for row in records)
    return {**result,"relation":{"family":FAMILY,"coefficient":coefficient,"total_occurrences":total,
                                "raw_pooled_mean_kl":raw,"weighted_pooled_kl":coefficient*raw,"rows":records}}


def _accumulate(total,new):
    for i,gradient in enumerate(new):
        if gradient is None:
            continue
        if total[i] is None:
            total[i] = gradient.detach()
        else:
            total[i].add_(gradient)


def _gradient_stats(reference,candidate):
    arrays = [[],[],[]]
    for r,c in zip(reference,candidate,strict=True):
        if r is not None:
            arrays[0].append(torch.linalg.vector_norm(r,dtype=torch.float64).item()**2)
        if c is not None:
            arrays[1].append(torch.linalg.vector_norm(c,dtype=torch.float64).item()**2)
        if r is not None and c is not None:
            arrays[2].extend(torch.dot(x.double(),y.double()).item() for x,y in
                             zip(r.reshape(-1).split(2**18),c.reshape(-1).split(2**18),strict=True))
    n,m = (math.sqrt(math.fsum(v)) for v in arrays[:2])
    dot = math.fsum(arrays[2])
    if not all(math.isfinite(x) for x in (n,m,dot)) or min(n,m) <= 0:
        raise ValueError("All-window calibration has a zero or nonfinite B4 gradient")
    return {"weighted_r1_grad_l2":n,"raw_minilm_grad_l2":m,
            "relation_gradient_cosine": max(-1.,min(1.,dot/(n*m))),
            "r1_unused_params":sum(r is None for r in reference),
            "minilm_unused_params":sum(c is None for c in candidate)}


def calibration_batch(native,objective,teacher,student,windows,pad,spec,definitions):
    """Zero-update relation gradients at one untouched matched logical B4."""
    trial = SimpleNamespace(family="trig_r1",scale=1,temperature=2,beta=.5)
    _check_recipe(windows,spec,definitions,trial)
    if teacher.training or any(p.requires_grad for p in teacher.parameters()) or not student.training:
        raise ValueError("Use the fixed evaluation teacher and unchanged native student training mode")
    rows,total = plan_windows(native,objective,windows)
    if not total:
        raise ValueError("No eligible pairs at the prescribed fit calibration anchor")
    params = tuple(p for p in student.parameters() if p.requires_grad)
    if len(params) != len({id(p) for p in params}) or not params:
        raise ValueError("Count each unique tied student parameter once")
    device = params[0].device
    r1_grad,mini_grad = [None]*len(params),[None]*len(params)
    traces = []
    for i,(window,row) in enumerate(zip(windows,rows,strict=True)):
        ids,attention,owned = native.collate((window,),pad,device)
        _matches_ids(ids,attention,window)
        if int(owned.sum()) != row.owned_targets:
            raise ValueError("Changed CE/KD next-token denominator at calibration anchor")
        log = {**row.record(total),"physical_row":i,"owned_mask":owned.tolist(),"raw_r1":0.,"raw_minilm":0.}
        if row.count:
            with native._autocast(device):
                hs,sp = _matched_capture(objective,student,native._hidden,ids,attention)
                with torch.no_grad():
                    ht,tp = _matched_capture(objective,teacher,native._hidden,ids,attention)
            r1,ids_record = native._semantic_terms(hs,ht,window,trial,spec,definitions,{})
            if (tuple(ids_record["pairs"]) != row.pairs or
                    tuple(k["offset"] for k in ids_record["keys"]) != tuple(row.start+p for p in row.positions) or
                    tuple(k["token_id"] for k in ids_record["keys"]) != row.token_ids):
                raise ValueError("R1 and projected QKV fit supports differ")
            mini = raw_row(objective,row,sp,tp)
            weight = row.count/total
            reference = 4*weight*r1["relation"]
            candidate = weight*mini
            _accumulate(r1_grad,torch.autograd.grad(reference,params,retain_graph=True,allow_unused=True))
            _accumulate(mini_grad,torch.autograd.grad(candidate,params,allow_unused=True))
            log.update(raw_r1=float(r1["relation"].detach()),raw_minilm=float(mini.detach()),
                       capture_dtypes={"student":str(sp.dtype),"teacher":str(tp.dtype)})
        traces.append(log)
    return {**_gradient_stats(r1_grad,mini_grad),"unique_student_tensors":len(params),
            "unique_student_parameter_count":sum(p.numel() for p in params),
            "logical_occurrences":total,"rows":traces,"precision":str(params[0].dtype),"device":str(device)}


def calibrate(native,objective,teacher,student,fit_batches,pad,spec,definitions):
    """Use precisely the first four B4s shared with the original sparse MiniLM calibration."""
    if len(fit_batches) < len(FIT_ANCHORS):
        raise ValueError("The registered fit anchor tape is incomplete")
    rows = [{"batch_one_based":i,**calibration_batch(native,objective,teacher,student,
                                                      fit_batches[i-1],pad,spec,definitions)}
            for i in FIT_ANCHORS]
    coefficient = objective.joint_gradient_calibration(rows)
    reference = math.hypot(*(x["weighted_r1_grad_l2"] for x in rows))
    raw = math.hypot(*(x["raw_minilm_grad_l2"] for x in rows))
    stored = float(torch.tensor(coefficient,dtype=torch.float32))
    return {"coefficient":coefficient,"fp32_coefficient":stored,"reference_r1_lambda":4,
            "weighted_r1_rss":reference,"raw_minilm_rss":raw,
            "fp32_application_achieved_ratio":stored*raw/reference,"anchors":rows}
