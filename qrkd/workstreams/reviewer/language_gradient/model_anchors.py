"""Independent CPU model-VJP check on the two pinned post-step ordinary-KD first-batch anchors."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

SHA={104729:"14ae9ec135fb32629e34d28bc0b0a93d9f2f9f6f3fad99d33b46680234be5e21",
     104759:"19507824abc477621a6b77c9d0f15bcb979a6b8e8f529e1479b7196bc9aa7f10"}
EDGES=[(0,1),(1,2),(0,1),(2,3)]
def h(b):
    return hashlib.sha256(b).hexdigest()
def hf(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def obj(v):
    return h(json.dumps(v,separators=(",",":"),sort_keys=True,ensure_ascii=False).encode())

def factor(raw):
    anchors=raw[0,[1,42,85,126],:]
    # Sum the eight bins for each wire before taking endpoint differences.
    theta=anchors.reshape(4,8,4,-1).mean(-1).sum(1)/math.sqrt(32)
    delta=torch.stack([theta[a]-theta[b] for a,b in EDGES])
    return torch.cos(.5*delta).square().prod(-1)

def inspect(seed,root,folder,teacher,tokens):
    source=folder/f"ordinary_kd-{seed}-first.json"
    assert hf(source)==SHA[seed]
    a=json.loads(source.read_bytes())
    state_path=Path(a["checkpoint"]["checkpoint_path"])
    assert hf(state_path)==a["checkpoint"]["checkpoint_sha256"]
    saved=torch.load(state_path,map_location="cpu",weights_only=True,mmap=True)
    cfg=GPT2Config.from_dict(saved["identity"]["architecture"])
    cfg._attn_implementation="sdpa"
    student=GPT2LMHeadModel(cfg).float()
    student.load_state_dict(saved["student"],strict=True)
    student.eval()
    assert all(getattr(cfg,k)==0 for k in ("embd_pdrop","attn_pdrop","resid_pdrop"))
    unique=list(student.named_parameters())
    assert len(unique)==76 and student.transformer.wte.weight is student.lm_head.weight
    assert saved["student"]["transformer.wte.weight"].untyped_storage().data_ptr()==saved["student"]["lm_head.weight"].untyped_storage().data_ptr()
    gd=[None]*len(unique);gr=None
    ce_numerator=kl_numerator=0.
    denom=sum(e["end"]-e["first_owned"] for e in a["registered_windows"])
    for j,w in enumerate(a["registered_windows"]):
        ids=tokens[w["document_id"]][w["start"]:w["end"]]
        assert obj(ids)==w["input_token_ids_sha256"]
        ids=torch.tensor([ids],dtype=torch.long)
        valid=w["first_owned"]-w["start"]-1
        mask=torch.ones_like(ids)
        with torch.no_grad():
            t=teacher.transformer(ids,attention_mask=mask,use_cache=False).last_hidden_state
            lt=teacher.lm_head(t[:,valid:-1,:]).squeeze(0)
        s=student.transformer(ids,attention_mask=mask,use_cache=False).last_hidden_state
        if j==0:
            kd_s=factor(s)
            kd_t=factor(t.detach())
            weighted=.025*.5*(kd_s-kd_t).square().mean()
            gr=torch.autograd.grad(weighted,[v for _,v in unique],retain_graph=True)
            assert not kd_t.requires_grad and all(r is not None for r in gr)
            huber=weighted.item()
        ls=student.lm_head(s[:,valid:-1,:]).squeeze(0)
        true_ids=ids[0,valid+1:]
        ce=F.cross_entropy(ls,true_ids,reduction="sum")
        p=F.log_softmax(lt/2,-1);q=F.log_softmax(ls/2,-1)
        kl=(4*(p.exp()*(p-q))).sum()
        ce_numerator+=ce.item();kl_numerator+=kl.item()
        loss=(ce+kl)*(.5/denom)
        partial=torch.autograd.grad(loss,[v for _,v in unique])
        for k,g in enumerate(partial):
            if gd[k] is None:
                gd[k]=g
            else:
                gd[k].add_(g)
    assert not any(p.grad is not None for p in teacher.parameters())
    l2_base=[];l2_rel=[];dots=[];per_tensor=[]
    for (name,_),g,r,reported in zip(unique,gd,gr,a["parameter_tensors"],strict=True):
        assert name==reported["name"]
        b=float(torch.linalg.vector_norm(g,dtype=torch.float64)); l=float(torch.linalg.vector_norm(r,dtype=torch.float64))
        exp=reported["gradient"]
        per_tensor.append({"name":name,"base_norm":b,"relation_norm":l,"reported_base_norm":exp["base_norm"],"reported_relation_norm":exp["other_norm"]})
        l2_base.append(b*b);l2_rel.append(l*l)
        dots.append(sum(float(torch.dot(x.double(),y.double())) for x,y in zip(g.flatten().split(262144),r.flatten().split(262144))))
    bn,rn=math.sqrt(math.fsum(l2_base)),math.sqrt(math.fsum(l2_rel))
    cos=math.fsum(dots)/(bn*rn)
    oracle=a["whole_model"]["gradient"]
    assert abs(bn/oracle["base_norm"]-1)<1e-4 and abs(rn/oracle["other_norm"]-1)<1e-4
    assert abs(cos-oracle["cosine"])<1e-5 and abs(huber/a["losses"]["first_row_relation"]["weighted_huber"]-1)<1e-4
    return {"seed":seed,"source_sha256":SHA[seed],"checkpoint_sha256":a["checkpoint"]["checkpoint_sha256"],"unique_params":len(unique),
            "elements":sum(v.numel() for _,v in unique),"tied_embedding":True,"teacher_adjoint_absent":True,"owned":denom,
            "ce":ce_numerator/denom,"T2_scaled_KL":kl_numerator/denom,"weighted_huber":huber,"base_norm":bn,"relation_norm":rn,
            "ratio":rn/bn,"cosine":cos,"per_tensor":per_tensor,"original_base_norm":oracle["base_norm"],"original_relation_norm":oracle["other_norm"],
            "method":"one FP32 CPU thread, full-vocab unsliced logits with explicit teacher-probability KL; written grouped Ry relation; no optimizer update or scores"}

def main(root,folder):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path=root/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model"
    assert hf(path/"model.safetensors")=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
    assert hf(path/"tokenizer.json")=="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    fit=root/"artifacts/proto001-wikitext-articles-v2/wikitext2.train.jsonl"
    assert hf(fit)=="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    required={"wikitext2:train:row22064","wikitext2:train:row31010"}
    records=[json.loads(v) for v in fit.read_bytes().splitlines()]
    tokens={r["document_id"]:tok.encode(r["text"],add_special_tokens=False).ids for r in records if r["document_id"] in required}
    assert tokens.keys()==required
    teacher=GPT2LMHeadModel.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    return [inspect(seed,root,folder,teacher,tokens) for seed in SHA]

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("raw",type=Path)
    args=parser.parse_args()
    print(json.dumps(main(args.root,args.raw),indent=2))
