"""One-thread CPU fit-only reconstruction, using a product-rule endpoint adjoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",USE_TF="0",USE_FLAX="0")
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_minilm"))
from calibration import EXPECTED_PLAN, positions, file_sha, stats

PAIRS=((0,1),(1,2),(0,1),(2,3))


def relation_sum(student,teacher,edges):
    """Return the sum over occurrences and its student raw-feature derivative."""
    s,t=(v.reshape(len(v),8,4,-1).mean(-1).sum(1)/math.sqrt(32) for v in (student,teacher))
    dangles=np.zeros_like(s)
    total=0.
    for a,b in edges:
        diff=s[a]-s[b]
        factors=np.cos(diff/2)**2
        target=np.prod(np.cos((t[a]-t[b])/2)**2)
        residual=np.prod(factors)-target
        total+=.5*residual**2
        for j in range(4):
            derivative=-.5*np.sin(diff[j])*np.prod(np.delete(factors,j))*residual
            dangles[a,j]+=derivative
            dangles[b,j]-=derivative
    width=student.shape[-1]//32
    raw=np.tile(np.repeat(dangles,width,axis=1),(1,8))/(width*math.sqrt(32))
    return total,raw


def fixtures():
    gen=np.random.default_rng(3370831)
    s,t=gen.normal(size=(4,64)),gen.normal(size=(4,96))
    direction=gen.normal(size=s.shape)
    raw,g=relation_sum(s,t,PAIRS)
    eps=1e-5
    fd=(relation_sum(s+eps*direction,t,PAIRS)[0]-relation_sum(s-eps*direction,t,PAIRS)[0])/(2*eps)
    assert abs(fd-np.sum(g*direction))<1e-7
    thin,gd=relation_sum(s,t,[PAIRS[k] for k in (0,1,3)])
    assert np.linalg.norm(g-gd)>1e-4 and raw>thin>0
    n=[1.,2.,3.,4.]; c=[9.,1.,2.,4.]
    ratio=4*math.hypot(*c)/math.hypot(*n)
    assert abs(ratio - sum(4*b/a for a,b in zip(n,c))/4)>.05
    assert math.isclose(ratio**2*sum(a*a for a in n),16*sum(b*b for b in c),rel_tol=2e-15)
    return {"signed_raw_direction":float(np.sum(g*direction)),"finite_difference":float(fd),"delta_after_dedup":raw-thin,
            "synthetic_rss_coefficient":ratio}


def gram(gs, names):
    out={}
    for (name,_),vectors in zip(names,zip(*gs,strict=True),strict=True):
        result=[]
        for a in range(3):
            for b in range(a,3):
                x,y=vectors[a].view(-1),vectors[b].view(-1)
                pairs=zip(x.split(262144),y.split(262144),strict=True)
                result.append(math.fsum(torch.dot(v.double(),w.double()).item() for v,w in pairs))
        out[name]=result
    return out


def main(root,native,partial_dir):
    began=time.perf_counter()
    cpu_began=time.process_time()
    partial_dir.mkdir(exist_ok=True)
    code_sha=file_sha(Path(__file__))
    synthetic=fixtures()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert subprocess.check_output(["git","-C",str(native),"rev-parse","HEAD"],text=True).strip()=="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
    sys.path.insert(0,str(native/"src"))
    from qrkd.comparative_language import load_lane,schedule_for
    from qrkd.comparative_design import digest
    from qrkd.training import model_digest
    model=root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model"
    assert file_sha(model/"model.safetensors")=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    reg=json.loads((native/"configs/experiments/base002_registration.json").read_bytes())
    spec=reg["native_training"]["language"]
    spec["owned_train_token_floor"]=32976
    train,_,meta=load_lane(root/"artifacts/proto001-wikitext-articles-v2","train",Tokenizer.from_file(str(model/"tokenizer.json")),vocab=50257)
    assert meta["payload_sha256"]=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    batches,schedule=schedule_for(train,reg,209837)
    assert schedule["schedule_sha256"]==EXPECTED_PLAN and len(batches)==127
    teacher=GPT2LMHeadModel.from_pretrained(model,local_files_only=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    cfg=GPT2Config(vocab_size=50257,n_positions=spec["positions"],n_layer=6,n_embd=384,n_head=6,use_cache=False,
        bos_token_id=50256,eos_token_id=50256,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)
    cfg._attn_implementation="sdpa"
    torch.manual_seed(13768155372034376328)
    student=GPT2LMHeadModel(cfg).train()
    init=model_digest(student)
    assert init=="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
    names=list(student.named_parameters()); params=[p for _,p in names]
    assert student.lm_head.weight is student.transformer.wte.weight and len({id(p) for p in params})==76 and sum(p.numel() for p in params)==30339456
    state=torch.get_rng_state().clone()
    out=[]
    for idx,batch in enumerate(batches[:4]):
        key=digest([list(w.ids) for w in batch])
        receipt=partial_dir/f"anchor-{idx}.json"
        if receipt.exists():
            cached=json.loads(receipt.read_bytes())
            assert cached["source_sha256"]==code_sha and cached["tape"]==EXPECTED_PLAN and cached["batch_ids_sha256"]==key
            assert cached["anchor"]["anchor"]==idx and cached["init"]==init
            out.append(cached["anchor"])
            continue
        counts=[sum(b<len(positions(w)) for _,b in PAIRS) for w in batch]
        n=sum(w.owned for w in batch)
        assert len(batch)==4 and min(counts)>0
        covered=[torch.zeros_like(p) for p in params];ordinary=[torch.zeros_like(p) for p in params]; sparse=None
        traces=[]
        for j,w in enumerate(batch):
            ids=torch.tensor([w.ids],dtype=torch.long)
            mask=torch.ones_like(ids)
            pos=positions(w)
            with torch.no_grad():
                ht=teacher.transformer(ids,attention_mask=mask,use_cache=False).last_hidden_state
            hs=student.transformer(ids,attention_mask=mask,use_cache=False).last_hidden_state
            edges=[(a,b) for a,b in PAIRS if b<len(pos)]
            val,grad=relation_sum(hs[0,pos].detach().double().numpy(),ht[0,pos].double().numpy(),edges)
            ext=torch.zeros_like(hs)
            ext[0,pos]=torch.as_tensor(grad,dtype=hs.dtype)
            parts=torch.autograd.grad(hs,params,grad_outputs=ext,retain_graph=True)
            for dst,g in zip(covered,parts,strict=True):dst.add_(g,alpha=1/sum(counts))
            if j==0:sparse=[g.div(counts[0]) for g in parts]
            del parts
            first=w.first_target-w.start
            with torch.no_grad():
                t=teacher.lm_head(ht[:,first-1:-1]).squeeze(0)
            s=student.lm_head(hs[:,first-1:-1]).squeeze(0)
            ce=F.cross_entropy(s,ids[0,first:],reduction="sum")
            kd=4*F.kl_div(F.log_softmax(s/2,dim=-1),F.log_softmax(t/2,dim=-1),reduction="sum",log_target=True)
            term=.5*(ce+kd)/n
            gt=torch.autograd.grad(term,params)
            for dst,g in zip(ordinary,gt,strict=True):dst.add_(g)
            del s,t,hs,ht,gt,ext,kd,ce,term
            traces.append({"doc":w.document_id,"start":w.start,"input_sha256":digest(w.ids),"owned":w.owned,
                           "positions":pos,"edges":edges,"relation_sum_from_manual_kernel":val})
        full=gram([ordinary,sparse,covered],names)
        dot=[math.fsum(g[k] for g in full.values()) for k in range(6)]
        norms=[math.sqrt(dot[j]) for j in (0,3,5)]
        cos=[dot[j]/(norms[a]*norms[b]) for j,a,b in [(1,0,1),(2,0,2),(4,1,2)]]
        assert min(norms)>0 and max(abs(q) for q in cos)<=1+1e-12
        out.append({"anchor":idx,"owned":n,"rows":traces,"norms_ordinary_sparse_covered":norms,
                    "cosines_ordinary_sparse__ordinary_covered__sparse_covered":cos,"unique_parameter_grams_upper":full})
        partial={"anchor":out[-1],"source_sha256":code_sha,"init":init,"tape":EXPECTED_PLAN,"batch_ids_sha256":key}
        tmp=receipt.with_suffix(".pending")
        tmp.write_bytes((json.dumps(partial,indent=2,allow_nan=False)+"\n").encode())
        tmp.replace(receipt)
        del ordinary,sparse,covered
    assert torch.equal(torch.get_rng_state(),state) and model_digest(student)==init
    assert all(p.grad is None for p in params) and all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    coef=4*math.hypot(*(r["norms_ordinary_sparse_covered"][2] for r in out))/math.hypot(*(r["norms_ordinary_sparse_covered"][1] for r in out))
    return {"init_sha256":init,"fit_schedule":EXPECTED_PLAN,"device":"CPU FP32; applied analytic FP64 raw adjoints through native FP32 graph",
            "cpu_process_seconds":time.process_time()-cpu_began,"wall_seconds":time.perf_counter()-began,
            "windows":16,"optimizer_steps":0,"validation_reads":0,"checks":synthetic,"anchors":out,"calibrated_cpu_coefficient":coef}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","native","output"):p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_bytes((json.dumps(main(a.root,a.native,a.output.with_name("anchor_receipts")),indent=2,allow_nan=False)+"\n").encode())
