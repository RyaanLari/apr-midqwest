"""CIRCUIT-LM-FIT01, one native fit batch at three frozen states."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")
import psutil
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

ROOT=Path(__file__).resolve().parents[3]
NATIVE_ROOT=Path(os.environ.get("QRKD_CIRCUIT_NATIVE_ROOT",r"C:/Users/Ryaan/.codex/worktrees/qrkd-experiments/qrkd/artifacts/base002-language-cuda-source-de70cf1"))
sys.path.insert(0,str(NATIVE_ROOT/"src"))
sys.path.insert(0,str(ROOT/"workstreams/tensor_networks/language_efficiency"))
from relation import relation
from qrkd.comparative_design import seed_for,digest
from qrkd.comparative_language import load_lane,schedule_for
from qrkd.comparative_language_train import _hidden,_semantic_terms
from qrkd.features import TokenKey
from qrkd.language_training import collate,tiled_token_sums
from qrkd.training import model_digest

NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
SEED=104729
STATES={"init":None,"ordinary_kd":"bc54aad8c7076d67648c0b9a5e06dddf4dcb304ebbcbd54d81d2c8f337a4d8b1",
        "trig_r1":"7b3b43538d3bd66033761e373404d814604b40639558fd64bdb5d015f681cbef"}
utc=lambda:datetime.now(timezone.utc).isoformat()
read=lambda p:json.loads(p.read_bytes())
git=lambda *x:subprocess.check_output(["git",*x],cwd=ROOT)

def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def identities(assets):
    reg=json.loads(git("show",NATIVE+":configs/experiments/base002_registration.json"))
    root=assets/"wikitext2-4080-four-v1-gtx1650-fallback-r1"
    paths={k:root/"trial"/f"trial__development__{k}__s{3 if k=='ordinary_kd' else 0}__104729" for k in ("ordinary_kd","trig_r1")}
    init=read(paths["ordinary_kd"]/"setup.json")["identity"]
    m=assets/"spec002-gpt2-checkpoint-20261122T050508Z/model"
    bank=assets/"proto001-wikitext-articles-v2"
    sources={str(p.name):sha(p) for p in (m/"model.safetensors",m/"tokenizer.json",bank/"wikitext2.train.jsonl",root/"results.csv")}
    assert sources["model.safetensors"]=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    assert sources["tokenizer.json"]=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    assert sources["wikitext2.train.jsonl"]=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    src={}
    for f in ("comparative_language_train","comparative_language","comparative_design","language_training","training","analytic","features","dense","mps","comparative_relations","baselines"):
        name="src/qrkd/"+f+".py"
        a=(NATIVE_ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        assert a==git("show",NATIVE+":"+name),name
        src[name]=sha256(a).hexdigest()
    tok=Tokenizer.from_file(str(m/"tokenizer.json"))
    fit,_,_=load_lane(bank,"train",tok,vocab=50257)
    schedule,tape=schedule_for(fit,reg,SEED)
    assert tape["schedule_sha256"]=="d1aa7aa48c27d5069a8e93afee940cfaf2c6941166e95bd856e8ca57ab910d6e"
    t=GPT2LMHeadModel.from_pretrained(m,local_files_only=True,use_safetensors=True,trust_remote_code=False,
                                         torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    cfg=GPT2Config.from_dict(init["architecture"]);cfg._attn_implementation="sdpa"
    assert (cfg.n_embd,cfg.n_head,cfg.n_layer,cfg.attn_pdrop,cfg.embd_pdrop,cfg.resid_pdrop)==(384,6,6,0,0,0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_for(reg["study_id"],SEED,"initialization"))
        s=GPT2LMHeadModel(cfg).float().train()
    assert model_digest(s)==init["initialization_sha256"]=="c37f1f7dcb4958986f47ca58d9ac64b0b05e5b42990a5fbc1ecdfa60563cdd5d"
    return reg,schedule[0],tape,paths,init,s,t,sources,src

def layer(name):
    if "transformer.h." in name:return "block_"+name.split(".")[2]
    if ".wte." in name:return "tied_token_embedding_lm_head"
    if ".wpe." in name:return "position_embedding"
    assert ".ln_f." in name
    return "final_layer_norm"

def gram(grads):
    a,b,c=grads
    terms=[[] for _ in range(6)]
    for v in zip(*(x.detach().reshape(-1).split(131072) for x in (a,b,c)),strict=True):
        x,y,z=(q.double() for q in v)
        for arr,m,n in zip(terms,(x,y,z,x,x,y),(x,y,z,y,z,z)):
            arr.append(torch.dot(m,n).item())
    return [math.fsum(q) for q in terms]

def geometry(items):
    aa,bb,cc,ab,ac,bc=map(math.fsum,zip(*items))
    n0,n1,n2=map(math.sqrt,(aa,bb,cc))
    assert min(n0,n1,n2)>0
    cosine=bc/(n1*n2)
    return {"norm_kd":n0,"norm_r1":n1,"norm_r2":n2,"dot_kd_r1":ab,"dot_kd_r2":ac,"dot_r1_r2":bc,
            "cos_kd_r1":ab/(n0*n1),"cos_kd_r2":ac/(n0*n2),"cos_r1_r2":cosine,
            "orthogonal_residual_r2_fraction":math.sqrt(max(0.,1-cosine**2))}

def run_state(s,t,reg,batch):
    named=list(s.named_parameters());pp=tuple(p for _,p in named)
    assert len(pp)==76 and sum(p.numel() for p in pp)==30339456 and s.lm_head.weight is s.transformer.wte.weight
    base=[None]*len(pp);relations=[];hashes=[];taps={};objective=[]
    spec=reg["native_training"]["language"]; kk=319
    assert [w.owned for w in batch]==[127,64,64,64] and spec["microbatch_rows"]==1
    for i,w in enumerate(batch):
        ids,att,mask=collate([w],s.config.eos_token_id,torch.device("cpu"))
        assert att.all() and mask.sum().item()==w.owned
        hashes.append(digest({"inputs":ids.tolist(),"attention":att.tolist(),"mask":mask.tolist()}))
        with torch.no_grad():
            ht=_hidden(t,ids,att)
        hs=_hidden(s,ids,att)
        ce,kd=tiled_token_sums(s,t,hs,ht,ids,mask,tile=spec["head_tile_tokens"],temperature=2,kd=True)
        base_loss=(ce+kd)/(2*kk)
        objective.append([ce.item(),kd.item()])
        if i==0:
            for r,family in ((1,"trig_r1"),(2,"dense_fidelity_r2")):
                terms,plan=_semantic_terms(hs,ht,w,SimpleNamespace(family=family,scale=1),spec,reg["losses"],{})
                assert plan["pairs"]==[(0,1),(1,2),(0,1),(2,3)]
                keys=[TokenKey(**v) for v in plan["keys"]]
                pos=[k.offset-w.start for k in keys]
                assert pos==[1,42,85,126] and all(k.document_id==w.document_id for k in keys)
                edges=torch.tensor(plan["pairs"],dtype=torch.long)
                pairs={}
                for backend in ("dense","transfer"):
                    sr=hs.detach()[0,pos,:].requires_grad_();tr=ht.detach()[0,pos,:].requires_grad_()
                    v=relation(sr,tr,edges,keys=keys,repetitions=r,backend=backend,coefficient=1.)
                    gs,gt=torch.autograd.grad(v.weighted_huber,(sr,tr),allow_unused=True)
                    assert gt is None and not v.teacher_values.requires_grad
                    pairs[backend]=(v.student_values.detach(),v.teacher_values.detach(),gs.detach(),v.weighted_huber.item())
                a,b=pairs.values()
                dscore=max((a[k]-b[k]).abs().max().item() for k in (0,1))
                dvjp=(a[2]-b[2]).abs().max().item()
                raw,*g=torch.autograd.grad(terms["relation"],(hs,*pp),retain_graph=True)
                relations.append(g)
                selected=raw[0,pos]
                outside=raw.clone();outside[0,pos]=0
                assert outside.count_nonzero()==0
                native_error=max((selected-a[2]).abs().max().item(),(selected-b[2]).abs().max().item())
                assert dscore<=3e-6 and max(dvjp,native_error)<=3e-7 and abs(terms["relation"].item()-a[3])<=3e-6
                assert torch.isfinite(raw).all() and raw.norm()>0
                taps[str(r)]={"loss":terms["relation"].item(),"student_scores":a[0].tolist(),"teacher_scores":a[1].tolist(),
                  "dense_transfer_score_err":dscore,"dense_transfer_vjp_err":dvjp,"native_vjp_err":native_error,
                  "raw_signed_values":selected.detach().tolist(),"raw_norm":raw.norm().item(),
                  "signed_raw_per_token_norms":selected.norm(dim=-1).tolist(),"teacher_derivative_absent":True}
            u,v=(torch.tensor(taps[str(r)]["raw_signed_values"],dtype=torch.float64).flatten() for r in (1,2))
            raw_gram=geometry([gram([u,u,v])])
        for j,g in enumerate(torch.autograd.grad(base_loss,pp)):
            if base[j] is None:base[j]=g
            else:base[j].add_(g)
    layers=defaultdict(list); tensor=[]
    for (name,_),x,y,z in zip(named,base,*relations,strict=True):
        g=gram([x,y,z]);layers[layer(name)].append(g);tensor.append(g)
    assert all(p.grad is None for p in t.parameters()) and all(p.grad is None for p in pp)
    return {"first_observation_utc":utc(),"whole":geometry(tensor),"layers":{k:geometry(v) for k,v in layers.items()},
            "raw_r1_r2_cos":raw_gram["cos_r1_r2"],"relations":taps,"mask_id_hashes":hashes,"ce_kd_token_sums_by_window":objective}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("artifacts",type=Path)
    p.add_argument("outdir",type=Path)
    args=p.parse_args()
    psutil.Process().cpu_affinity([6]);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    start=utc();print("start",start,os.getpid(),flush=True)
    reg,batch,tape,paths,init,s,t,sources,src=identities(args.artifacts)
    metrics={}
    for state,expected in STATES.items():
        if expected:
            path=paths[state]/"student.latest.pt"
            assert sha(path)==expected
            saved=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
            assert saved["step"]==127 and saved["owned_tokens"]==32812
            s.load_state_dict(saved["student"],strict=True);del saved
        row=run_state(s,t,reg,batch)
        prior=args.artifacts/"grad-lm-01-full1"/(("initialization" if state=="init" else state)+"-104729-first.json")
        old=read(prior)
        assert row["mask_id_hashes"]==old["losses"]["microbatch_input_and_mask_sha256"]
        x=old["whole_model"]["gradient"]
        base_err=abs(row["whole"]["norm_kd"]/x["base_norm"]-1)
        rel_err=abs(.025*row["whole"]["norm_r1"]/x["other_norm"]-1)
        assert max(base_err,rel_err)<1e-4
        row["prior_grad_reference"]={"file":prior.name,"sha256":sha(prior),"r1_norm_rel_err":rel_err,"kd_norm_rel_err":base_err}
        metrics[state]=row
        print("observation",state,row["first_observation_utc"],row["whole"]["cos_r1_r2"],flush=True)
    ratio=metrics["init"]["whole"]["norm_r1"]/metrics["init"]["whole"]["norm_r2"]
    for v in metrics.values():
        g=v["whole"];v["strength"]={}
        for w in (.025,4.):
            a,b=w,w*ratio
            v["strength"][str(w)]={"r1_lambda":a,"r2_lambda":b,"r1_to_kd":a*g["norm_r1"]/g["norm_kd"],
              "r2_to_kd":b*g["norm_r2"]/g["norm_kd"],"r2_to_r1":b*g["norm_r2"]/(a*g["norm_r1"]),
              "kd_directional_derivative_kd_only":-g["norm_kd"]**2,
              "kd_directional_derivative_kd_plus_r1":-g["norm_kd"]**2-a*g["dot_kd_r1"],
              "kd_directional_derivative_kd_plus_r2":-g["norm_kd"]**2-b*g["dot_kd_r2"]}
    cos=statistics.median(r["whole"]["cos_r1_r2"] for r in metrics.values())
    diversity=sum(v["whole"]["cos_r1_r2"]<=.99 and v["whole"]["orthogonal_residual_r2_fraction"]>=.1 for v in metrics.values())
    stable=all(.5<=metrics[s]["strength"]["4.0"]["r2_to_r1"]<=2 for s in ("ordinary_kd","trig_r1"))
    influence=sum(v["strength"]["4.0"]["r2_to_kd"]>=.005 and v["whole"]["cos_kd_r2"]>=-.1 for v in metrics.values())
    out={"source_commit":git("rev-parse","HEAD").decode().strip(),"native":NATIVE,"native_files_sha256":src,
         "source_files_sha256":sources,"disk_checkpoints_sha256":STATES,"initialization_sha256":init["initialization_sha256"],
         "seed":SEED,"tape":tape["schedule_sha256"],"windows":tape["scheduled_windows"][0],"owned_targets":319,
         "states":metrics,"pilot_screen":{"median_cosine":cos,"cutoff":.95,"pass":cos<=.95},
         "ancillary_rule":{"direction_qualifying_states":diversity,"both_terminal_ratio_in_range":stable,
          "practical_qualifying_states":influence,"pass":diversity>=2 and stable and influence>=2},
         "one_B4_norm_ratio_init":ratio,"start_utc":start,"finish_utc":utc(),"pid":os.getpid(),"threads":1,"affinity":[6],
         "torch":torch.__version__,"peak_wset":getattr(psutil.Process().memory_info(),"peak_wset",None),
         "optimizer_updates":0,"development_scores":0}
    (args.outdir/"observed.json").write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print("finished",out["pilot_screen"],out["ancillary_rule"],flush=True)

if __name__=="__main__":
    main()
