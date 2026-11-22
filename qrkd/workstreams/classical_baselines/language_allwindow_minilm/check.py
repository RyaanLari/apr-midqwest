"""Synthetic native-loop and signed-tape checks with no model, corpus or optimizer step."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent/"language_minilm"),str(ROOT/"src")]
import objective
from qrkd import comparative_language_train as native
from qrkd.comparative_design import Trial, digest
from qrkd.language_training import Window

import adapter

NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
COVER_TAPE = "cbfe4911f6f67a928fa9572c4d39835cf35b40cf"
COVER_PATH = "workstreams/quantum_extensions/language_pair_coverage/windows.jsonl"
SPEC = {"microbatch_rows":1,"logical_rows":4,"n_qubits":4,"head_tile_tokens":8}
DEFS = {"huber_delta":1,"rkd_distance_weight":.1,"rkd_angle_weight":.1}
TRIAL = Trial("fixture","fit_only",adapter.FAMILY,0,209837,2,.5,.37,1)
ORDINARY = replace(TRIAL,family="ordinary_kd",slot=3,relation_coefficient=0)
VOCAB = 13


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Projection(torch.nn.Module):
    def __init__(self,width,seed):
        super().__init__()
        gen=torch.Generator().manual_seed(seed)
        self.table=torch.nn.Parameter(.4*torch.randn((VOCAB,3*width),generator=gen))
        self.bias=torch.nn.Parameter(torch.zeros(3*width))
    def forward(self,tokens):
        return self.table[tokens]+self.bias


class Decoder(torch.nn.Module):
    def __init__(self,width,seed):
        super().__init__()
        self.h=torch.nn.ModuleList([torch.nn.Module()])
        self.h[0].attn=torch.nn.Module()
        self.h[0].attn.c_attn=Projection(width,seed)
    def forward(self,input_ids,attention_mask,use_cache,return_dict):
        q,k,v=self.h[0].attn.c_attn(input_ids).chunk(3,dim=-1)
        signal=.3*q+.5*k.tanh()+v
        active=attention_mask[...,None]
        hs=(signal*active).cumsum(1)/active.cumsum(1).clamp_min(1)
        return SimpleNamespace(last_hidden_state=hs)


class Toy(torch.nn.Module):
    def __init__(self,width,seed):
        super().__init__()
        self.transformer=Decoder(width,seed)
        self.lm_head=torch.nn.Linear(width,VOCAB,bias=False)
        g=torch.Generator().manual_seed(seed+718)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn((VOCAB,width),generator=g)/math.sqrt(width))
        # One alias is intentionally present and must be counted only once.
        self.alias=self.transformer.h[0].attn.c_attn.table


class NoOptimizer:
    def __init__(self,m):
        self.m=m
        self.actual_steps=0
    def zero_grad(self,set_to_none=True):
        self.m.zero_grad(set_to_none=set_to_none)
    def step(self):
        self.actual_steps+=1
        raise AssertionError("A synthetic gradient witness must never update parameters")


class BackwardOnly:
    def scale(self,scalar):
        return scalar
    def step(self,optimizer):
        assert isinstance(optimizer,NoOptimizer)
    def update(self):
        pass
    def get_scale(self):
        return 1.
    def is_enabled(self):
        return False


def toy_windows(phase=0,all_empty=False):
    lengths = (2,2,2,2) if all_empty else (2,6,5,7)
    owned = (1,1,1,1) if all_empty else (1,2,3,6)
    return tuple(Window(document_id=f"toy-document-{w}",epoch=0,start=7*w,
                        first_target=7*w+length-n,
                        ids=tuple((t*2+w*3+phase)%VOCAB for t in range(length)))
                 for w,(length,n) in enumerate(zip(lengths,owned,strict=True)))


def direct_kl(s,t,positions,pairs):
    """Unbatched independent role/head KL with explicit variable-length key slices."""
    out=[]
    for route in range(3):
        for head in range(12):
            ss=32*(route*12+head)
            tt=64*(route*12+head)
            a,b=s[0,:,ss:ss+32],t.detach()[0,:,tt:tt+64]
            for i,j in pairs:
                q=positions[max(i,j)]
                eligible=[k for k in positions if k<=q]
                u=torch.stack([torch.sum(a[q]*a[k])/math.sqrt(32) for k in eligible])
                v=torch.stack([torch.sum(b[q]*b[k])/8. for k in eligible])
                lp,lq=u-torch.logsumexp(u,0),v-torch.logsumexp(v,0)
                out.append(torch.sum(torch.exp(lq)*(lq-lp)))
    return torch.stack(out).mean()


def direct_update(teacher,student,windows):
    base,raw_mini,raw_r1,projections = [],[],[],[]
    counts = []
    denominator = sum(w.owned for w in windows)
    for window in windows:
        ids,att,owns = native.collate((window,),0,torch.device("cpu"))
        with objective.capture_final_qkv(student) as sc, objective.capture_final_qkv(teacher) as tc:
            hs=native._hidden(student,ids,att)
            with torch.no_grad():
                ht=native._hidden(teacher,ids,att)
        ce,kd=native.tiled_token_sums(student,teacher,hs,ht,ids,owns,tile=8,temperature=2,kd=True)
        base.append((ce+kd)*.5/denominator)
        anchors=tuple(native._eligible_positions(window))
        edges=tuple(x for x in ((0,1),(1,2),(0,1),(2,3)) if max(x)<len(anchors))
        counts.append(len(edges))
        projections.append((sc[0],tc[0],anchors,edges))
        if edges:
            raw_mini.append(direct_kl(sc[0],tc[0],anchors,edges))
            trial=replace(TRIAL,family="trig_r1",relation_coefficient=4)
            raw,_=native._semantic_terms(hs,ht,window,trial,SPEC,DEFS,{})
            raw_r1.append(raw["relation"])
        else:
            raw_mini.append(hs[0,0,0]*0)
            raw_r1.append(hs[0,0,0]*0)
    total=sum(counts)
    return sum(base),sum(x*n/total for x,n in zip(raw_mini,counts,strict=True)), \
        sum(x*n/total for x,n in zip(raw_r1,counts,strict=True))*4,raw_mini,projections,counts


def grad_error(observed,reference):
    return max((a.double()-b.double()).abs().max().item() for a,b in zip(observed,reference,strict=True))


def fit_fixture():
    student,teacher=Toy(384,72557).train(),Toy(768,88731).eval().requires_grad_(False)
    init=digest([v.detach().sum().item() for v in student.parameters()])
    params=tuple(student.parameters())
    assert len(params)==3 and len(tuple(student.named_parameters(remove_duplicate=False)))==4
    windows=toy_windows()
    opt,scaler=NoOptimizer(student),BackwardOnly()
    native_report = native.train_update(teacher,student,opt,scaler,windows,0,SPEC,DEFS,ORDINARY,{})
    native_grads = [g.grad.clone() for g in params]
    branched_report = adapter.train_update(native,objective,teacher,student,opt,scaler,windows,0,SPEC,DEFS,ORDINARY,{})
    assert native_report==branched_report and all(torch.equal(p.grad,g) for p,g in zip(params,native_grads))
    orig_hidden,orig_combine=native._hidden,native.baselines.combine_losses
    report=adapter.train_update(native,objective,teacher,student,opt,scaler,windows,0,SPEC,DEFS,TRIAL,{})
    assert (native._hidden,native.baselines.combine_losses)==(orig_hidden,orig_combine)
    for k in ("task_ce_sum","kd_sum","valid_targets","scale_before","scale_after"):
        assert native_report[k]==report[k]
    rel=report["relation"]
    assert [r["occurrence_count"] for r in rel["rows"]]==[0,2,3,4] and rel["total_occurrences"]==9
    assert [r["query_occurrences"] for r in rel["rows"]]==[[],[1,1],[1,2,1],[1,2,1,3]]
    assert [r["causal_key_counts"] for r in rel["rows"]]==[[],[2,2],[2,3,2],[2,3,2,4]]
    observed=[g.grad.clone() for g in params]
    b,m,r,row,projections,counts=direct_update(teacher,student,windows)
    summed=b+TRIAL.relation_coefficient*m
    base_grads=torch.autograd.grad(b,params,retain_graph=True)
    combined=torch.autograd.grad(summed,params,retain_graph=True)
    e=grad_error(observed,combined)
    b_error=grad_error(native_grads,base_grads)
    assert e<3e-7 and b_error<3e-7
    assert math.isclose(report["objective"],summed.item(),abs_tol=5e-7)
    assert math.isclose(rel["raw_pooled_mean_kl"],m.item(),abs_tol=2e-7)
    g_r=torch.autograd.grad(r,params,retain_graph=True,allow_unused=True)
    g_m=torch.autograd.grad(m,params,retain_graph=True,allow_unused=True)
    direct_norm=lambda gg: math.sqrt(math.fsum(float(g.double().norm())**2 for g in gg if g is not None))
    norms=adapter.calibration_batch(native,objective,teacher,student,windows,0,SPEC,DEFS)
    for k,v in (("weighted_r1_grad_l2",direct_norm(g_r)),("raw_minilm_grad_l2",direct_norm(g_m))):
        assert math.isclose(v,norms[k],rel_tol=2e-6), (k,v,norms[k])
    rowwise=[]
    for x,n in zip(row,counts,strict=True):
        if n:
            grads=torch.autograd.grad(x*n/sum(counts),params,retain_graph=True,allow_unused=True)
            rowwise.append(direct_norm(grads))
    wrong=math.hypot(*rowwise)
    assert abs(wrong-norms["raw_minilm_grad_l2"])>1e-4
    mean_of_means=math.fsum(x.item() for x,n in zip(row,counts,strict=True) if n)/3
    assert abs(mean_of_means-m.item())>1e-4
    sp,tp,anchors,pairs=projections[-1]
    prior=objective.causal_qkv_relation(sp,tp,anchors,((0,1),))
    x,y=sp.detach().clone(),tp.detach().clone()
    x[:,anchors[1]+1:]+=10
    y[:,anchors[1]+1:]-=9
    assert torch.equal(prior,objective.causal_qkv_relation(x,y,anchors,((0,1),)))
    masked=torch.autograd.grad(prior,sp)[0]
    assert torch.count_nonzero(masked[:,anchors[1]+1:])==0
    assert adapter.plan_windows(native,objective,toy_windows(all_empty=True))[1]==0
    empty_base = native.train_update(teacher,student,opt,scaler,toy_windows(all_empty=True),0,SPEC,DEFS,ORDINARY,{})
    empty_grads = [g.grad.clone() for g in params]
    empty_candidate = adapter.train_update(native,objective,teacher,student,opt,scaler,toy_windows(all_empty=True),
                                           0,SPEC,DEFS,TRIAL,{})
    assert empty_candidate["relation"]["total_occurrences"]==0 and empty_candidate["objective"]==empty_base["objective"]
    assert all(torch.equal(g,p.grad) for g,p in zip(empty_grads,params))
    assert opt.actual_steps==0 and all(p.grad is None for p in teacher.parameters())
    assert digest([v.detach().sum().item() for v in student.parameters()])==init
    calibrated=adapter.calibrate(native,objective,teacher,student,[toy_windows(i) for i in range(4)],0,SPEC,DEFS)
    assert [a["batch_one_based"] for a in calibrated["anchors"]]==[1,2,3,4]
    assert math.isclose(calibrated["weighted_r1_rss"]/calibrated["raw_minilm_rss"],calibrated["coefficient"],rel_tol=1e-12)
    invalid=[]
    for bad in ([toy_windows()]*3,[toy_windows(all_empty=True)]+[toy_windows()]*3):
        try:
            adapter.calibrate(native,objective,teacher,student,bad,0,SPEC,DEFS)
        except ValueError as exc:
            invalid.append(str(exc))
    assert len(invalid)==2
    assert opt.actual_steps==0 and digest([v.detach().sum().item() for v in student.parameters()])==init
    return {"same_native_zero_arm_exact":True,"no_edges_base_exact":True,"masked_future":True,
            "ordinary_base_max_gradient_error":b_error,"combined_max_gradient_error":e,
            "logical_targets":report["valid_targets"],"row_occurrences":counts,
            "mini_pooled":rel["raw_pooled_mean_kl"],"wrong_equal_active_row_mean":mean_of_means,
            "direct_joint_qkv_norm":norms["raw_minilm_grad_l2"],"wrong_rss_across_B1":wrong,
            "weighted_all_window_r1_norm":norms["weighted_r1_grad_l2"],
            "synthetic_coefficient":calibrated["coefficient"],
            "calibration_fp32_achieved_ratio":calibrated["fp32_application_achieved_ratio"],
            "rejected_calibration_packets":invalid,"tied_alias_counted_once":True,"teacher_gradient_none":True}


def replay_fit_metadata():
    """Read only the prior signed window-count ledger, with placeholder inputs of its exact lengths."""
    source=git("show",f"{COVER_TAPE}:{COVER_PATH}")
    rows=[json.loads(line) for line in source.splitlines()]
    assert len(rows)==508
    occurrences=[]
    for i in range(0,len(rows),4):
        prefix=rows[i:i+4]
        assert [r["slot"] for r in prefix]==[0,1,2,3]
        assert all(r["step"]==i//4+1 for r in prefix)
        windows=tuple(Window(r["article"],0,r["start"],r["first_target"],(0,)*(r["end"]-r["start"]))
                      for r in prefix)
        plans,total=adapter.plan_windows(native,objective,windows)
        for p,r in zip(plans,prefix,strict=True):
            assert [p.start+j for j in p.positions]==r["anchors"] and p.count==r["pairs"]
        occurrences.append(total)
    assert len(occurrences)==127 and sum(occurrences)==2030 and occurrences[:4]==[16]*4
    return {"source_commit":COVER_TAPE,"signed_metadata_sha256":sha(source),"windows":len(rows),
            "steps":len(occurrences),"matched_occurrences":sum(occurrences),"first_four_occurrences":occurrences[:4],
            "ids_and_values_loaded":False,"tokens":"placeholder IDs; checked positions and multiplicity only"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    files=("features.py","language_training.py","comparative_language_train.py","baselines.py")
    native_hashes={}
    for f in files:
        path="src/qrkd/"+f
        native_blob=git("show",f"{NATIVE}:{path}")
        assert (ROOT/path).read_bytes().replace(b"\r\n",b"\n")==native_blob
        native_hashes[path]=sha(native_blob)
    result={"source_commit":git("rev-parse","HEAD").decode().strip(),"native_source_sha256":native_hashes,
            "sparse_objective_sha256":sha(Path(objective.__file__).read_bytes().replace(b"\r\n",b"\n")),
            "verified_fit_tape":replay_fit_metadata(),"fixture":fit_fixture(),"torch":torch.__version__,
            "model_weight_loads":0,"corpus_loads":0,"optimizer_updates":0,"gpu_calls":0,"score_reads":0}
    with args.output.open("x",encoding="utf8") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("passed synthetic all-window MiniLM and 508-row tape-identity checks")


if __name__=="__main__":
    main()
