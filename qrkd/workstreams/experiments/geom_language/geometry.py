"""Prospectively fixed auxiliary geometry for the BASE WikiText-2 trainer."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from itertools import permutations
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Geometry:
    arm: str
    tap: str
    bins: int
    normalize: str
    count: int
    scale: float
    coefficient: float
    correspondence: str = "matched"


def arm_table(trial):
    base=Geometry("base","final_ln_f",32,"width32",4,trial.scale,trial.relation_coefficient)
    arms=[base,
        replace(base,arm="tap",tap="penultimate_block_then_same_ln_f"),
        replace(base,arm="pooling",bins=16),
        replace(base,arm="normalization",normalize="row_l2"),
        replace(base,arm="tuple_count",count=8),
        replace(base,arm="relation_weight",coefficient=.1 if trial.relation_coefficient==.025 else .025),
        replace(base,arm="input_scale",scale=2 if trial.scale==1 else 1),
        replace(base,arm="permuted_teacher",correspondence="cycle"),
        replace(base,arm="kd_anchor",coefficient=0)]
    return {arm.arm:arm for arm in arms}


def pair_rows(length,limit):
    prefix=[p for p in ((0,1),(1,2),(0,1),(2,3)) if p[1]<length]
    if limit==4:
        return prefix
    if limit!=8 or length>4:
        raise ValueError("The registered fit uses up to four endpoints and eight ordered occurrences.")
    additional=[p for p in permutations(range(length),2) if p not in prefix]
    return (prefix+additional)[:limit]


def pooled(hidden,positions,geometry):
    hidden=hidden[0,list(positions)].float()
    if hidden.shape[-1]%geometry.bins:
        raise ValueError("Model hidden width does not divide into the fixed pooled bins.")
    return hidden.reshape(len(positions),geometry.bins,hidden.shape[-1]//geometry.bins).mean(-1)


def scaled(rows,geometry):
    if geometry.normalize=="width32":
        return rows*(geometry.scale/math.sqrt(32))
    if geometry.normalize=="row_l2":
        return F.normalize(rows,p=2,dim=-1,eps=1e-12)*geometry.scale
    raise ValueError("Unexpected registered row scale rule.")


def evaluate(s,t,window,geometry,native,dense,baselines):
    pos=native._eligible_positions(window)
    pairs=pair_rows(len(pos),geometry.count)
    sample=f"{window.epoch}/{window.document_id}/{window.start}-{window.end}"
    keys=[asdict(native.features.TokenKey(sample,window.document_id,window.start+p,window.ids[p])) for p in pos]
    teacher_pairs=pairs
    if pairs and geometry.correspondence=="cycle":
        teacher_pairs=[((i+1)%len(pos),(j+1)%len(pos)) for i,j in pairs]
    plan={"keys":keys,"pairs":pairs,"teacher_pairs":teacher_pairs,"geometry":asdict(geometry),
          "pooled_width":geometry.bins}
    if not pairs:
        return None,plan
    ps=scaled(pooled(s,pos,geometry),geometry)
    pt=scaled(pooled(t.detach(),pos,geometry),geometry)
    spec=dense.KernelSpec(4,1,"fidelity")
    si=torch.tensor(pairs,dtype=torch.long,device=ps.device)
    ti=torch.tensor(teacher_pairs,dtype=torch.long,device=pt.device)
    ks=dense.pair_values(ps,si,spec).values
    kt=dense.pair_values(pt,ti,spec).values
    if torch.is_grad_enabled() and (not ks.requires_grad or kt.requires_grad):
        raise RuntimeError("The selected relation must differentiate only through the student.")
    return baselines.relation_loss(ks,kt,delta=1),plan


@contextmanager
def taps(student,teacher):
    saved={}
    def observe(role):
        def capture(_module,_inputs,output):
            saved[role]=output if isinstance(output,torch.Tensor) else output[0]
        return capture
    with student.transformer.h[-2].register_forward_hook(observe("student")), teacher.transformer.h[-2].register_forward_hook(observe("teacher")):
        yield saved


def earlier(student,teacher,saved):
    with torch.no_grad():
        t=teacher.transformer.ln_f(saved["teacher"])
    return student.transformer.ln_f(saved["student"]),t


@contextmanager
def substitute(student,teacher,geometry,native,dense,baselines):
    """Adapt only the auxiliary semantic term inside this separate GEOM process."""
    original=native._semantic_terms
    if geometry.arm in ("base","kd_anchor") or geometry.arm=="relation_weight":
        yield
        return
    with taps(student,teacher) as saved:
        def replacement(hs,ht,window,trial,spec,definitions,calibration):
            if geometry.tap!="final_ln_f":
                hs,ht=earlier(student,teacher,saved)
            loss,plan=evaluate(hs,ht,window,geometry,native,dense,baselines)
            return ({"relation":loss} if loss is not None else {}),plan
        native._semantic_terms=replacement
        try:
            yield
        finally:
            native._semantic_terms=original
