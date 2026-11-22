"""Review one committed candidate from raw hidden tensors and one fixed LU1 train batch."""
import argparse
from dataclasses import dataclass,replace
from datetime import datetime,timezone
from hashlib import file_digest,sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")
import numpy as np
import psutil
import torch
from oracle import edges,objective,positions,synthetic

ROOT=Path(__file__).resolve().parents[3]
NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
NATIVE_ROOT=Path(os.environ.get("QRKD_CIRCUIT_NATIVE_ROOT",
    "C:/Users/Ryaan/.codex/worktrees/qrkd-experiments/qrkd/artifacts/base002-language-cuda-source-de70cf1"))
OLD_COMPILER="70493a7"
sys.path.insert(0,str(NATIVE_ROOT/"src"))
from qrkd import comparative_language_train as native
from qrkd.comparative_design import digest,seed_for
from qrkd.comparative_language import load_lane,schedule_for
from qrkd.language_training import Window,collate,tiled_token_sums
from qrkd.training import model_digest
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

git=lambda *args:subprocess.check_output(["git",*args],cwd=ROOT)
utc=lambda:datetime.now(timezone.utc).isoformat()
blob=lambda c,p:git("show",c+":"+p)
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

@dataclass(frozen=True)
class Trial:
    family:str="trig_r1"
    relation_coefficient:float=4.
    beta:float=.5
    temperature:int=2
    scale:float=1.

class NoUpdate:
    def __init__(self,student):self.student,self.requested=student,0
    def zero_grad(self,set_to_none=True):self.student.zero_grad(set_to_none=set_to_none)
    def step(self):self.requested+=1

def compare_raw(producer,reg):
    ws_raw,ss,tt,controls=synthetic()
    ww=[Window(w.document_id,w.epoch,w.start,w.first_target,w.ids) for w in ws_raw]
    spec=reg["native_training"]["language"];defs=reg["losses"];rows=[]
    orig=native._hidden
    def fake(model,ids,att):
        return model.pop(0)
    native._hidden=fake
    try:
        for label,ws,s,t in (("uneven",ww,ss,tt),("all_empty",[ww[0]]*4,ss,tt)):
            val,gr,expected=objective(ws,s,t)
            student=[torch.from_numpy(v.copy()).float().requires_grad_()[None] for v in s]
            teacher=[torch.from_numpy(v.copy()).float()[None] for v in t]
            sources=student.copy();fixed=teacher.copy()
            losses=[]
            with producer.intercept(native,teacher,student,ws,spec,defs,Trial(),{}) as trace:
                for index in range(4):
                    leaf=native._hidden(student,None,None)
                    frozen=native._hidden(teacher,None,None)
                    base=leaf.sum()*0
                    losses.append(native.baselines.combine_losses({"task":base,"output_kd":base},{"task":.5,"output_kd":.5}))
                    assert not frozen.requires_grad
            total=sum(losses)
            signed=torch.autograd.grad(total,sources)
            err=max(np.max(np.abs(x.detach().numpy()[0]-y)) for x,y in zip(signed,gr))
            verr=abs(float(total.detach())-val)
            assert verr < 3e-6 and err < 3e-7
            for w,e,row in zip(ws,expected,trace):
                assert e["count"]==row["occurrence_count"] and row["document_id"]==w.document_id
                abspos=[k["offset"] for k in row["keys"]]
                assert [(abspos[i]-w.start,abspos[j]-w.start) for i,j in row["pairs"]]==edges(w)
                assert all(k["document_id"]==w.document_id and k["token_id"]==w.ids[k["offset"]-w.start] for k in row["keys"])
            assert native._hidden is fake
            rows.append({"label":label,"value_error":verr,"max_signed_raw_vjp_abs_error":float(err),"counts":[v["count"] for v in expected]})
    finally:
        native._hidden=orig
    return {"controls":controls,"production_cases":rows}

def models(assets,reg):
    ledger=assets/"proto001-wikitext-articles-v2"
    model_dir=assets/"spec002-gpt2-checkpoint-20261122T050508Z/model"
    assert sha(model_dir/"model.safetensors")=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    assert sha(model_dir/"tokenizer.json")=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    assert sha(ledger/"wikitext2.train.jsonl")=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    fit,_,_=load_lane(ledger,"train",Tokenizer.from_file(str(model_dir/"tokenizer.json")),vocab=50257)
    # The native P1 dose stops at its token floor; the LU1 tape always ends after exactly 127 B4s.
    # Only the actual first B4 is needed; bind it independently to the separate LU1 compiler receipt.
    scheduled,tape=schedule_for(fit,reg,209837)
    assert len(scheduled)>=127 and digest(tape["scheduled_windows"][:127])=="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
    cfgfile=assets/"wikitext2-4080-four-v1-gtx1650-fallback-r1/trial/trial__development__ordinary_kd__s3__104729/setup.json"
    cfg=GPT2Config.from_dict(read(cfgfile)["identity"]["architecture"]);cfg._attn_implementation="sdpa"
    assert (cfg.n_embd,cfg.n_layer,cfg.n_head,cfg.attn_pdrop,cfg.resid_pdrop)==(384,6,6,0,0)
    torch.manual_seed(seed_for(reg["study_id"],209837,"initialization"))
    s=GPT2LMHeadModel(cfg).float().train()
    assert model_digest(s)=="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
    t=GPT2LMHeadModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True,
                                      torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    return s,t,scheduled[0]

def real(producer,reg,assets):
    s,t,ws=models(assets,reg)
    params=tuple(s.parameters())
    assert len(params)==76 and sum(x.numel() for x in params)==30339456
    initial=model_digest(s)
    M=sum(len(edges(w)) for w in ws);N=sum(w.owned for w in ws)
    assert len(ws)==4 and M==16
    base=[None]*len(params);rel=[None]*len(params)
    terms=[]; rows=[]; prefix_check={}; per_row=[]; sparse=None
    spec,defs=reg["native_training"]["language"],reg["losses"]
    for index,w in enumerate(ws):
        ids,att,mask=collate([w],s.config.eos_token_id,torch.device("cpu"))
        assert len(w.ids)==128 and mask.sum()==w.owned
        for k in positions(w):
            assert mask[0,k].item() and att[0,k].item() and k+1<len(w.ids)
        with torch.no_grad():ht=native._hidden(t,ids,att)
        hs=native._hidden(s,ids,att)
        if index==0:
            # Alter only tokens strictly later than the first anchor. Both transformers are causal.
            stop=positions(w)[0]+1
            suffix=ids.clone();suffix[:,stop:]=(suffix[:,stop:]+3727)%50257
            with torch.no_grad():
                for role,model,original in (("teacher",t,ht),("student",s,hs)):
                    changed=native._hidden(model,suffix,att)
                    pre=(original[:,:stop]-changed[:,:stop]).abs().max().item()
                    post=(original[:,stop:]-changed[:,stop:]).abs().max().item()
                    assert pre<3e-6 and post>1e-3
                    prefix_check[role]={"max_earlier_hidden_error":pre,"max_changed_suffix_error":post}
        ce,kd=tiled_token_sums(s,t,hs,ht,ids,mask,tile=spec["head_tile_tokens"],temperature=2,kd=True)
        total=(ce+kd)/(2*N)
        # Explicit detached raw-coordinate adjoint supplies the model derivative through the actual student graph.
        value,adj,_=objective([w],[hs.detach().numpy()[0]],[ht.detach().numpy()[0]],4*len(edges(w))/M)
        gb=torch.autograd.grad(total,params,retain_graph=True)
        gr=torch.autograd.grad(hs,params,torch.tensor(adj[0][None],dtype=hs.dtype))
        # gr is the derivative of the λ4 globally weighted occurrence sum for this row.
        squared=math.fsum(float(torch.linalg.vector_norm(v,dtype=torch.float64))**2 for v in gr)
        per_row.append(math.sqrt(squared))
        if index==0:
            sparse=[g.detach().clone()*(M/len(edges(w))) for g in gr]
        for j,(g,h) in enumerate(zip(gb,gr)):
            if base[j] is None:base[j],rel[j]=g,h
            else:base[j].add_(g);rel[j].add_(h)
        terms.append([float(ce.detach()),float(kd.detach()),value])
        rows.append({"doc":w.document_id,"start":w.start,"first_target":w.first_target,"owned":w.owned,
                     "source_ids_sha256":digest(list(w.ids)),"predictor_offsets":positions(w),"semantic_edges":edges(w)})
        del gb,gr,hs,ht
    def forward(trial):
        blank=NoUpdate(s)
        out=producer.train_update(native,t,s,blank,torch.amp.GradScaler("cuda",enabled=False),ws,s.config.eos_token_id,spec,defs,trial,{})
        assert blank.requested==1 and all(p.grad is None for p in t.parameters())
        return out
    def compare(current,base,other):
        worst=0.;xs=[];ys=[]
        for p,a,b in zip(current,base,other):
            for u,g,h in zip(p.grad.flatten().split(131072),a.flatten().split(131072),b.flatten().split(131072)):
                target=g.double()+h.double()
                delta=u.double()-target
                worst=max(worst,delta.abs().max().item())
                xs.append(delta.square().sum().item());ys.append(target.square().sum().item())
        out={"max_abs":worst,"relative_l2":math.sqrt(math.fsum(xs)/math.fsum(ys)),"reference_l2":math.sqrt(math.fsum(ys))}
        assert worst<=2e-5 and out["relative_l2"]<=1e-5
        return out
    def signed_dot(a,b):
        terms=[]
        for u,v in zip(a,b):
            for x,y in zip(u.flatten().split(131072),v.flatten().split(131072)):
                terms.append(torch.dot(x.double(),y.double()).item())
        return math.fsum(terms)
    nb,nr,ns=(math.sqrt(signed_dot(v,v)) for v in (base,rel,sparse))
    strength={"ordinary_kd_norm":nb,"covered_lambda4_relation_norm":nr,"sparse_lambda4_relation_norm":ns,
              "covered_to_sparse_ratio":nr/ns,"covered_to_kd_ratio":nr/nb,"sparse_to_kd_ratio":ns/nb,
              "covered_sparse_cos":signed_dot(rel,sparse)/(nr*ns),"covered_kd_cos":signed_dot(rel,base)/(nr*nb),
              "sparse_kd_cos":signed_dot(sparse,base)/(ns*nb),"four_contribution_norms_at_global_weights":per_row}
    candidate=forward(Trial())
    combined=compare(params,base,rel)
    relation_expected=math.fsum(v[2] for v in terms)
    merr=abs(relation_expected-candidate["relation"]["weighted_pooled_huber"])
    assert merr < 3e-6
    base_run=forward(replace(Trial(),family="ordinary_kd",relation_coefficient=0))
    errors=max((p.grad-g).abs().max().item() for p,g in zip(params,base))
    assert errors < 2e-5 and base_run["relation"] is None and model_digest(s)==initial
    base_scalar=(math.fsum(v[0] for v in terms)+math.fsum(v[1] for v in terms))/(2*N)
    assert abs(base_scalar-base_run["objective"])<3e-6 and abs(base_scalar+relation_expected-candidate["objective"])<3e-6
    for key in ("task_ce_sum","kd_sum","valid_targets"):
        assert base_run[key]==candidate[key]
    for w,rec in zip(ws,candidate["relation"]["rows"]):
        pp=[k["offset"]-w.start for k in rec["keys"]]
        assert [(pp[i],pp[j]) for i,j in rec["pairs"]]==edges(w)
    return {"seed":209837,"init":initial,"windows":rows,"owned_targets":N,"edge_total":M,"model_gradients":combined,
            "ordinary_kd_gradient_max_error":errors,"candidate_minus_kd_objective":candidate["objective"]-base_run["objective"],
            "explicit_weighted_relation":relation_expected,"pooled_relation_abs_error":merr,"native_model_parameters":sum(p.numel() for p in params),
            "objective_abs_error":abs(base_scalar+relation_expected-candidate["objective"]),
            "ce_kd_sum_identical":True,"same_batch_effective_strength":strength,"prefix_perturbation":prefix_check,"updated_parameters":0}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("producer");ap.add_argument("--source",type=Path,help="Read exact precommit bytes when producer argument is the expected SHA-256");ap.add_argument("--artifacts",type=Path);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    psutil.Process().cpu_affinity([6]);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    p="workstreams/experiments/language_pair_coverage/pair_support.py"
    code=a.source.read_bytes() if a.source else blob(a.producer,p)
    if a.source:
        assert sha256(code).hexdigest()==a.producer
    module=ModuleType("coverage_candidate");exec(compile(code,p,"exec"),module.__dict__)
    source_hash={}
    for k in ("comparative_language_train","features","language_training","comparative_relations","baselines"):
        f="src/qrkd/"+k+".py";raw=blob(NATIVE,f)
        assert raw==(NATIVE_ROOT/f).read_bytes().replace(b"\r\n",b"\n");source_hash[f]=sha256(raw).hexdigest()
    reg=json.loads(blob(NATIVE,"configs/experiments/base002_registration.json"))
    t0=utc()
    print("start",os.getpid(),t0,flush=True)
    results={"review_commit":git("rev-parse","HEAD").decode().strip(),"producer":a.producer,"producer_sha256":sha256(code).hexdigest(),
             "native":NATIVE,"native_sha256":source_hash,"utc_start":t0,"pid":os.getpid(),"cpu_threads":1,"synthetic":compare_raw(module,reg)}
    if a.artifacts:
        limit=threading.Timer(100,lambda:os._exit(124));limit.daemon=True;limit.start()
        results["fit_only"]=real(module,reg,a.artifacts)
        limit.cancel()
    results.update(utc_end=utc(),peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None),development_score_calls=0,optimizer_updates=0)
    a.out.write_bytes((json.dumps(results,indent=2)+"\n").encode())
    print("passed",results.get("fit_only",{}).get("model_gradients",{}),flush=True)

if __name__=="__main__":
    main()
