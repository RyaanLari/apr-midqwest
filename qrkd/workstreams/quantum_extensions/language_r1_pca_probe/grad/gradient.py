"""W2-PCA-R1-GRAD: frozen CPU student gradients. No optimizer or held-out evaluation."""
import argparse
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import pickle
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",USE_TF="0",USE_FLAX="0")
import numpy as np
import psutil
import torch

OLD="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
BASE="5dceda7897ba8184ce0c017b7c971f4ba79e8b25"
GEOM="840cdd06b9487b0f13e0594416811694e55de41d"
COMPACT="a69940bce95e3c8dee7cd549c56710431d875689"
ALT="handoff/language-minilm-v1/peer/fit-only-alternative/"
LOCATION="handoff/language-minilm-v1/peer/w2-pca-r1-probe-v1/"
BASIS="bfefade1a38222bc80f82f83ab56596843aae7da586ebcbe2c2917142dba5c84"
TEACHER="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
INIT="c37f1f7dcb4958986f47ca58d9ac64b0b05e5b42990a5fbc1ecdfa60563cdd5d"
EDGES=((0,1),(1,2),(0,1),(2,3))
HELD=(34,73,115)
LAMBDA=4.


def sha(data): return hashlib.sha256(data).hexdigest()


def filehash(path):
    with path.open("rb") as handle: return hashlib.file_digest(handle,"sha256").hexdigest()


def git(repo,ref,name,digest=None):
    raw=subprocess.check_output(["git","-C",str(repo),"show",ref+":"+name])
    if digest and sha(raw)!=digest: raise ValueError(f"Wrong pin: {name}")
    return raw


def snapshot_rng():
    return dict(python=sha(pickle.dumps(random.getstate())),numpy=sha(pickle.dumps(np.random.get_state())),
                torch=sha(torch.get_rng_state().numpy().tobytes()))


def native_api(repo):
    sys.path[:0]=[str(repo/"src"),str(repo/"scripts")]
    from qrkd.language_training import collate,tiled_token_sums,Window
    from qrkd.comparative_language_train import _hidden
    from qrkd.training import model_digest
    return SimpleNamespace(collate=collate,sums=tiled_token_sums,hidden=_hidden,digest=model_digest,window=Window)


def read_real(repo,root):
    # Only hash native sources used for this fit-only route. Worktree checkout may use CRLF.
    native_files=["src/qrkd/"+n+".py" for n in ("language_training","comparative_language_train","training","comparative_language","comparative_design","baselines")]
    native_files+=["scripts/run_comparative_language.py","configs/experiments/base002_registration.json"]
    pinned={}
    for name in native_files:
        ref=git(repo,BASE,name)
        assert (repo/name).read_bytes().replace(b"\r\n",b"\n")==ref.replace(b"\r\n",b"\n")
        pinned[name]=sha(ref)
    api=native_api(repo)
    from tokenizers import Tokenizer
    from transformers import GPT2Config,GPT2LMHeadModel
    from qrkd.comparative_design import digest
    from qrkd.comparative_language import load_lane,schedule_for
    from run_comparative_language import initialized_student
    e=json.loads(git(repo,OLD,ALT+"enrollment.json","5028b4590708cc6837ba56f523588f68b55eb0117cd6fcc9a79c07a64cc07091"))
    orig={b["actual_zero_based"]:b for b in e["batches"]}
    expected=json.loads(git(repo,GEOM,LOCATION+"geometry.json","b1977f939929faf9a0ee83b9389087f5cdefa86f5665086e4694818f4bb42f45"))
    assert expected["advance"] and tuple(expected["held_ids"])==HELD
    basis_archive=np.load(BytesIO(git(repo,GEOM,LOCATION+"frozen-bases.npz",BASIS)),allow_pickle=False)
    bases={}
    for role in ("student","teacher"):
        m,v=basis_archive[role+"_mean"],basis_archive[role+"_basis"]
        pin=expected["fitting"]["role_fits"][role]
        assert sha(m.tobytes())==pin["mean_sha256"] and sha(v.tobytes())==pin["basis_sha256"]
        bases[role]=(torch.from_numpy(m.astype("float32")),torch.from_numpy(v.astype("float32")))
    compact=np.load(BytesIO(git(repo,COMPACT,ALT+"selected-native-rows/selected-native-rows.npz",
                                "2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460")),allow_pickle=False)
    ledger=root/"proto001-wikitext-articles-v2"
    model=root/"spec002-gpt2-checkpoint-20261122T050508Z/model"
    assert filehash(ledger/"wikitext2.train.jsonl")==e["fit_file_sha256"]
    assert filehash(model/"tokenizer.json")==e["tokenizer_file_sha256"] and filehash(model/"model.safetensors")==TEACHER
    reg=json.loads(git(repo,BASE,"configs/experiments/base002_registration.json"))
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    docs,_,_=load_lane(ledger,"train",tok,vocab=50257)
    plan,tape=schedule_for(docs,reg,104729)
    assert tape["schedule_sha256"]==e["fit_tape_sha256"]
    batches={}
    for n in HELD:
        batch=plan[n]; pin=orig[n]
        ids,attention,mask=api.collate(batch,50256,torch.device("cpu"))
        assert digest(dict(ids=ids.tolist(),attention=attention.tolist(),owned=mask.tolist()))==pin["ids_attention_owned_sha256"]
        assert tape["scheduled_windows"][n]==pin["full_B4"] and int(mask.sum())==pin["full_owned_count"]==256
        assert list(map(tuple,pin["relative_pair_order"]))==list(EDGES)
        batches[n]=(batch,pin["positions_row0"],{r:compact[f"fit-{n:03d}-{r}"] for r in bases})
    teacher=GPT2LMHeadModel.from_pretrained(model,local_files_only=True,use_safetensors=True,trust_remote_code=False,
                                            torch_dtype=torch.float32,attn_implementation="sdpa")
    cfg=reg["native_training"]["language"]
    config=GPT2Config(vocab_size=teacher.config.vocab_size,n_positions=cfg["positions"],n_layer=cfg["student_layers"],
                      n_embd=cfg["student_width"],n_head=cfg["student_heads"],use_cache=False,
                      bos_token_id=teacher.config.bos_token_id,eos_token_id=teacher.config.eos_token_id,
                      resid_pdrop=cfg["dropout"],embd_pdrop=cfg["dropout"],attn_pdrop=cfg["dropout"])
    config._attn_implementation="sdpa"
    student=initialized_student(reg["study_id"],104729,config,torch.device("cpu"))
    assert api.digest(student)==INIT and cfg["dropout"]==0 and cfg["head_tile_tokens"]==8
    return api,student,teacher,batches,bases,dict(native_source_hashes=pinned,teacher_file_sha256=TEACHER,
            basis_sha256=BASIS,source_tape_sha256=tape["schedule_sha256"],expected_unique_parameters=30339456,
            pad=50256,geometry_source=GEOM,model_forwards_scope="train-only"),expected["held"]


def dense(theta):
    state=torch.ones(len(theta),1,dtype=theta.dtype)
    for q in theta.T:
        ry=torch.stack((torch.cos(q/2),torch.sin(q/2)),dim=1)
        state=(state[:,:,None]*ry[:,None,:]).flatten(start_dim=1)
    for c in range(3):
        perm=[i^(1<<(2-c)) if i&(1<<(3-c)) else i for i in range(16)]
        state=state[:,perm]
    return state


def auxiliary(s,t,bases,use_dense):
    ed=torch.tensor(EDGES,dtype=torch.long)
    values=[]; receipt={}
    for role,x in (("student",s),("teacher",t.detach())):
        mu,V=bases[role]
        theta=(x-mu)@V*math.sqrt(8/x.shape[1])
        d=theta[ed[:,0]]-theta[ed[:,1]]
        if use_dense:
            y=dense(theta)
            v=(y[ed[:,0]]*y[ed[:,1]]).sum(1).square()
        else: v=torch.cos(d/2).square().prod(-1)
        factors=torch.cos(d/2).square().detach()
        partial=torch.stack([-.5*torch.sin(d[:,q].detach())*factors[:,[j for j in range(4) if j!=q]].prod(1) for q in range(4)],dim=1)
        assert torch.isfinite(x).all() and torch.isfinite(d).all() and torch.isfinite(v).all() and torch.isfinite(partial).all()
        values.append(v)
        receipt[role]=dict(scores=v.detach().tolist(),signed_wire_derivatives=partial.tolist(),
                           wraps=int((abs(d)>math.pi).sum()),below_01=int((v<.01).sum()),above_99=int((v>.99).sum()))
    s,t=values
    assert s.requires_grad and not t.requires_grad
    loss=torch.nn.functional.huber_loss(s,t,delta=1.,reduction="mean")
    receipt.update(raw_huber=loss.item(),student_minus_teacher=(s-t).detach().tolist())
    return LAMBDA*loss,receipt


def accumulate(a,b):
    # FP64 reductions in chunks avoid transient copies of the entire 19M-element tied embedding.
    total=[0.]*4
    maximum=0.
    for i in range(0,a.numel(),65536):
        x=a.reshape(-1)[i:i+65536].detach().double()
        y=b.reshape(-1)[i:i+65536].detach().double()
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        d=y-x
        for j,z in enumerate((x@x,y@y,x@y,d@d)): total[j]+=float(z)
        maximum=max(maximum,float(abs(d).max()))
    return total,maximum


def describe(v):
    xx,yy,xy,dd=map(float,v)
    x,y=math.sqrt(xx),math.sqrt(yy)
    return dict(reference_l2=x,comparison_l2=y,signed_dot=xy,ratio=y/x if x>1e-12 else None,
                cosine=xy/(x*y) if min(x,y)>1e-12 else None,difference_l2=math.sqrt(dd),
                relative_difference=math.sqrt(dd)/x if x>1e-12 else None)


def group(name):
    bits=name.split(".")
    if name.startswith("transformer.h."): return ".".join(bits[:3])
    return ".".join(bits[:2]) if len(bits)>2 else bits[0]


def comparison(names,params,a,b,include_names):
    records={}; groups={}; val=np.zeros(4); mx=0.; zeros=[[],[]]
    for n,p,x,y in zip(names,params,a,b,strict=True):
        if x is None: x=torch.zeros_like(p); zeros[0].append(n)
        if y is None: y=torch.zeros_like(p); zeros[1].append(n)
        v,m=accumulate(x,y); v=np.array(v)
        val+=v; mx=max(mx,m)
        key=group(n)
        groups[key]=groups.get(key,np.zeros(4))+v
        if include_names: records[n]={"elements":p.numel(),**describe(v)}
    return dict(all=describe(val),maximum_coordinate_difference=mx,by_layer={k:describe(v) for k,v in groups.items()},
                by_parameter=records,unused_in_graph=zeros)


def measure(api,student,teacher,batches,bases,meta,expected):
    teacher.requires_grad_(False).eval()
    student.train()
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert student.lm_head.weight is student.transformer.wte.weight
    all_params=list(student.named_parameters())
    names=[n for n,p in all_params]
    params=tuple(p for n,p in all_params)
    assert len({id(p) for p in params})==len(params) and sum(p.numel() for p in params)==meta["expected_unique_parameters"]
    before=(api.digest(student),api.digest(teacher),snapshot_rng())
    results={}
    for idx,(windows,pos,archived) in batches.items():
        tick=time.perf_counter()
        owned=sum(w.owned for w in windows)
        student.zero_grad(set_to_none=True)
        ce_total=kd_total=0.
        for slot,w in enumerate(windows):
            ids,attention,mask=api.collate([w],meta["pad"],torch.device("cpu"))
            with torch.no_grad(): ht=api.hidden(teacher,ids,attention)
            hs=api.hidden(student,ids,attention)
            if slot==0:
                xs,xt=hs[0,pos],ht[0,pos]
                agreement={}
                if archived:
                    for role,raw in (("student",xs),("teacher",xt)):
                        d=float(np.max(abs(raw.detach().numpy()-archived[role])))
                        agreement[role]=d
                        assert d<1e-4,(idx,role,d)
                loss,aux=auxiliary(xs,xt,bases,False)
                q=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                if expected:
                    for role in bases:
                        discrepancy=np.max(abs(np.array(aux[role]["scores"])-expected[str(idx)]["pca"]["roles"][role]["scores"]))
                        assert discrepancy<2e-5,(idx,role,discrepancy)
                parity=None
                if idx==next(iter(batches)):
                    other,dr=auxiliary(xs,xt,bases,True)
                    q_dense=torch.autograd.grad(other,params,retain_graph=True,allow_unused=True)
                    parity=comparison(names,params,q,q_dense,False)
                    parity["score_max_abs"]=max(abs(x-y) for role in bases for x,y in zip(aux[role]["scores"],dr[role]["scores"]))
                    all_g=parity["all"]
                    parity["pass"]=(parity["score_max_abs"]<=3e-6 and parity["maximum_coordinate_difference"]<=3e-6
                                    and all_g["relative_difference"]<=3e-4 and all_g["cosine"]>=.99999)
                    del q_dense,other
            ce,kd=api.sums(student,teacher,hs,ht,ids,mask,tile=8,temperature=2.,kd=True)
            ce_total+=ce.item(); kd_total+=kd.item()
            (.5*(ce+kd)/owned).backward()
            del ce,kd,hs,ht
        assert all(p.grad is None for p in teacher.parameters())
        out=comparison(names,params,[p.grad for p in params],q,True)
        assert out["all"]["reference_l2"]>1e-12 and math.isfinite(out["all"]["ratio"])
        results[idx]=dict(base_vs_lambda4=out,auxiliary=aux,raw_anchor_max_abs_vs_archive=agreement,
                          owned=owned,base_ce=ce_total/owned,base_temperature2_kd=kd_total/owned,
                          base_loss=.5*(ce_total+kd_total)/owned,weighted_relation=loss.item(),
                          dense_check=parity,wall_s=time.perf_counter()-tick)
        del q,loss
    student.zero_grad(set_to_none=True)
    after=(api.digest(student),api.digest(teacher),snapshot_rng())
    assert before==after and not torch.cuda.is_initialized()
    typical=statistics.median(r["base_vs_lambda4"]["all"]["ratio"] for r in results.values())
    parity=next(iter(results.values()))["dense_check"]["pass"]
    return dict(cases=results,median_norm_ratio=typical,median_in_band=.01<=typical<=.10,
                passes=bool(parity and .01<=typical<=.10),unique_parameters=sum(p.numel() for p in params),
                unique_trainable_tensors=len(params),tied_lm_head=True,student_state_before_after=before[0],
                teacher_state_before_after=before[1],rng_before_after=before[2],parameter_updates=0,
                model_forwards_per_role=sum(len(b[0]) for b in batches.values()),eligibility="request same-matrix fitting-only transfer if passes")


def smoke(repo):
    api=native_api(repo)
    class Stack(torch.nn.Module):
        def __init__(self,width):
            super().__init__()
            self.wte=torch.nn.Embedding(31,width)
            self.h=torch.nn.ModuleList([torch.nn.Linear(width,width)])
            self.ln_f=torch.nn.LayerNorm(width)
        def forward(self,input_ids,**kwargs):
            x=self.wte(input_ids)
            for layer in self.h: x=x+torch.tanh(layer(x))
            return SimpleNamespace(last_hidden_state=self.ln_f(x))
    class Tiny(torch.nn.Module):
        def __init__(self,width):
            super().__init__()
            self.transformer=Stack(width);self.lm_head=torch.nn.Linear(width,31,bias=False)
            self.lm_head.weight=self.transformer.wte.weight
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37091)
        s,t=Tiny(16),Tiny(24)
        bases={r:(torch.randn(w),torch.linalg.qr(torch.randn(w,4))[0]) for r,w in (("student",16),("teacher",24))}
    batches={}
    for n in HELD:
        windows=[api.window(f"fit{n}-{i}",0,0,1 if i==0 else 3,tuple((n+i+7*j)%31 for j in range(8+i))) for i in range(4)]
        batches[n]=(windows,[0,2,4,6],None)
    return api,s,t,batches,bases,dict(expected_unique_parameters=sum(p.numel() for p in s.parameters()),pad=0,synthetic=True),None


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--inputs",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--cpu",type=int,required=True)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if not a.smoke and not a.inputs: ap.error("--inputs is required on the peer")
    start=time.perf_counter()
    psutil.Process().cpu_affinity([a.cpu])
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if a.out.exists(): raise FileExistsError(a.out)
    data=smoke(a.repo.resolve()) if a.smoke else read_real(a.repo.resolve(),a.inputs.resolve())
    result=measure(*data)
    if a.smoke: assert result["cases"][34]["dense_check"]["pass"]
    result.update(protocol="65878cb0fb7f1b08a73788f23ed31eca87b19103",runner_sha256=filehash(Path(__file__)),
                  source=data[-2],cuda_initialized=torch.cuda.is_initialized(),wall_s=time.perf_counter()-start,
                  peak_working_set_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None),cpu_affinity=psutil.Process().cpu_affinity(),
                  torch=str(torch.__version__),numpy=np.__version__,smoke=a.smoke)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(result,indent=2,allow_nan=False)+"\n"
    with a.out.open("x",encoding="utf8",newline="\n") as f: f.write(payload)
    print(json.dumps(dict(passes=result["passes"],median_norm_ratio=result["median_norm_ratio"],output_sha256=filehash(a.out))))
