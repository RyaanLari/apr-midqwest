"""Retokenize the sealed G2 fixture and replay packed versus independently derived isolated contexts."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="2"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
import transformers

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import language_eval as le,language_model_eval
from select_fixture import bind,canon,read,sha

HERE=Path(__file__).resolve().parent
OLD_FP32="0144118ac6b8171a4f7477e946729df6423230d4"
WEIGHT="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
ACQ="8191551dfc12762b09dbb6167920b2f503e96e02c01f1df120a9182863556a76"
REV="607a30d783dfa663caf39e06633721c8d4cfcd7e"


def write(path,value):
    path.write_bytes((json.dumps(value,indent=1,allow_nan=False)+"\n").encode())


def historical_fp32():
    # Carry the original diagnostic implementation unchanged. Public CPU FP64 keeps its original guard.
    module=types.ModuleType("qrkd._g2_historical_fp32")
    module.__package__="qrkd"
    blob=subprocess.check_output(["git","show",OLD_FP32+":src/qrkd/language_model_eval.py"],cwd=ROOT)
    exec(compile(blob,OLD_FP32+":src/qrkd/language_model_eval.py","exec"),module.__dict__)
    return module,sha(blob)


def documents(fixture,canonical,modeldir,acq):
    tokenizer=transformers.AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False,
                                                          use_fast=True,add_prefix_space=False)
    tokenizer.model_max_length=1000000
    source=canonical/"artifacts/spec002-language-sources-20261122T045645Z/prepared"
    docs=[]
    tokens={}
    for case in fixture["cases"]:
        file=source/(case["corpus"]+"-"+case["split"]+".jsonl")
        bind(file,fixture["inputs_sha256"][file.name])
        with file.open(encoding="utf8") as stream:
            native=next(r for r in map(json.loads,stream) if r["document_id"]==case["document_id"])
        text=canon(native["text"])
        assert sha(text.encode())==case["text_sha256"]
        ids=tokenizer(text,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert len(ids)==case["full_token_count"] and ids[:case["first_tokens"]]==case["tokens"]
        tokens[case["document_id"]]=ids[:case["first_tokens"]]
        docs.append(le.SourceDocument(case["document_id"],case["corrected_component"],native["split"],text))
    audit=le.audit_corpus("G2 six training and development excerpts",sha((HERE/"fixture.json").read_bytes()),docs)
    tokenizer_id=le.TokenizerIdentity("openai-community/gpt2",REV,len(tokenizer),
               tuple((f,acq["files"][f]["sha256"]) for f in ("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt")),
               bos_id=tokenizer.bos_token_id,eos_id=tokenizer.eos_token_id,pad_id=tokenizer.eos_token_id)
    return audit,tokens,tokenizer_id


def mask_probe(model,adapter,rows,packed):
    def grouped(row):
        return [(next(k[0] for k in row.target_keys[p[0]:p[-1]+1] if k is not None),p)
                for seg,grp in itertools.groupby(enumerate(row.segment_ids),key=lambda q:q[1])
                if seg is not None for p in [[t[0] for t in grp]]]
    cross=next((i,p,q) for i,row in enumerate(rows) for p,q in zip(grouped(row),grouped(row)[1:]) if p[0]!=q[0])
    i,(left_doc,left),(right_doc,right)=cross
    row=rows[i]
    def changed(row,indices,offset):
        tok=list(row.input_ids)
        for j in indices:
            tok[j]=(tok[j]+offset)%50257
        return replace(row,input_ids=tuple(tok))
    def native(row,query_key=False):
        mask=(torch.tensor([row.attention_allowed()]) if query_key else
              torch.tensor([[s is not None for s in row.segment_ids]]))
        return model(torch.tensor([row.input_ids]),attention_mask=mask.long(),position_ids=torch.tensor([row.position_ids]),
                     use_cache=False,return_dict=True).logits[0]
    neighbor=changed(row,left,1907)
    future=changed(row,[right[-1]],3011)
    padi=next(j for j,r in enumerate(rows) if None in r.segment_ids)
    padrow=rows[padi]
    padidx=[j for j,v in enumerate(padrow.segment_ids) if v is None]
    assert all(padrow.input_ids[j]!=0 for j in padidx)
    pad=replace(padrow,input_ids=tuple(0 if s is None else k for s,k in zip(padrow.segment_ids,padrow.input_ids)))
    fresh={"neighbor":adapter.row_logits(model,neighbor,execution="packed"),"future":adapter.row_logits(model,future,execution="packed"),
           "pads":adapter.row_logits(model,pad,execution="packed"),"wrong":native(row),"wrong_neighbor":native(neighbor)}
    deltas={}
    def residual(name,a,b,positions):
        d=(a[positions]-b[positions]).abs()
        maxima,loc=d.max(1)
        deltas[name]={"positions":positions,"max_abs_by_position":maxima.tolist(),"argmax_vocab":loc.tolist(),"max":maxima.max().item()}
    residual("neighbor",fresh["neighbor"],packed[i],right)
    residual("future",fresh["future"],packed[i],right[:-1])
    residual("changed_own",fresh["future"],packed[i],[right[-1]])
    residual("pads",fresh["pads"],packed[padi],[j for j in range(len(padrow.input_ids)) if j not in padidx])
    residual("wrong_neighbor",fresh["wrong_neighbor"],fresh["wrong"],right)
    wrong_nll=[]
    for j in right:
        if row.target_keys[j] is not None:
            target=row.input_ids[j]
            def loss(logits):
                v=logits[j-1].double()
                return (torch.logsumexp(v,0)-v[target]).item()
            wrong_nll.append({"key":row.target_keys[j],"packed":loss(packed[i]),"wrong":loss(fresh["wrong"])})
    try:
        native(row,True)
        exc=None
    except RuntimeError as err:
        exc=str(err)
    return {"packed_row":i,"left_doc":left_doc,"right_doc":right_doc,"left_indices":left,"right_indices":right,
            "wrong_mask_nll":wrong_nll,"wrong_mask_nll_max":max(abs(r["packed"]-r["wrong"]) for r in wrong_nll),
            "padding_row":padi,"pad_indices":padidx,"padded_output_nonzeros":torch.count_nonzero(fresh["pads"][padidx]).item(),
            "mutated_input_ids":{"neighbor":neighbor.input_ids,"future":future.input_ids,"padding":pad.input_ids},
            "perturbation_tensor_sha256":{n:sha(t.numpy().tobytes()) for n,t in fresh.items()},
            "deltas":deltas,"public_3d_mask_failure":exc}


def verify_split(model,adapter,cases,corpus,tokens,tokenizer_id,lane,tol,out):
    selected={k:tokens[k] for k in tokens if k in {c["document_id"] for c in cases if c["lane"]==lane}}
    official_name={"train":"train","dev":"validation"}[lane]
    plan=le.make_plan(corpus,official_name,tokenizer_id,selected,context_tokens=12,stride=5,row_tokens=39,
                      pack=True,add_bos=False,add_eos=False)
    targets={(name,k) for name,t in selected.items() for k in range(1,len(t))}
    assert set(plan.expected_targets)==targets and len(targets)==(54 if lane=="train" else 39)
    packed=[]
    objects=[]
    trace=[]
    seen=set()
    for r,row in enumerate(plan.rows):
        a=adapter.row_logits(model,row,execution="packed")
        b=adapter.row_logits(model,row,execution="segmented")
        packed.append(a)
        n=row.input_ids.__len__()
        c=torch.zeros_like(a)
        spans=[]
        for seg,positions in itertools.groupby(range(n),key=lambda i:row.segment_ids[i]):
            pos=list(positions)
            if seg is None:
                continue
            first=next(v for i in pos if (v:=row.target_keys[i]) is not None)
            doc,j=first
            # Absolute target arithmetic is independent of the evaluator's window iterator.
            end=min(len(selected[doc]),12+5*max(0,(j-12)//5+1))
            start=max(0,end-12)
            expect=selected[doc][start:end]
            assert list(row.input_ids[pos[0]:pos[-1]+1])==expect and list(row.position_ids[pos[0]:pos[-1]+1])==list(range(len(expect)))
            native=model(torch.tensor([expect]),use_cache=False,return_dict=True).logits[0]
            c[pos]=native
            spans.append({"segment":seg,"doc":doc,"absolute_window":[start,end],"positions":pos})
            for i in pos:
                k=row.target_keys[i]
                if k is None:
                    continue
                assert i>pos[0] and k==(doc,start+i-pos[0]) and k not in seen and k in targets
                seen.add(k)
                token=row.input_ids[i]
                def nll(q):
                    vec=q[i-1].double()
                    return (torch.logsumexp(vec,0)-vec[token]).item()
                trace.append({"key":k,"row":r,"predictor":i-1,"target_id":token,"context_start":start,
                              "context_ids":selected[doc][start:k[1]],"packed_nll":nll(a),"segmented_nll":nll(b),"stock_nll":nll(c)})
        active=[j for j,s in enumerate(row.segment_ids) if s is not None]
        errors={}
        for name,ref in (("segmented",b),("independent_stock",c)):
            err=(a[active]-ref[active]).abs()
            maxima,locations=err.max(1)
            idx=int(maxima.argmax())
            errors[name]={"max":maxima[idx].item(),"position":active[idx],"vocab_id":int(locations[idx]),
                          "active_positions":active,"max_by_position":maxima.tolist(),"vocab_id_by_position":locations.tolist()}
        # Persist full-vocabulary outputs for every active and padded position in both inherited execution modes.
        np.save(out/f"{lane}.row{r}.packed.npy",a.numpy(),allow_pickle=False)
        np.save(out/f"{lane}.row{r}.segmented.npy",b.numpy(),allow_pickle=False)
        objects.append({"row":r,**asdict(row),"allowed":row.attention_allowed(),"independent_spans":spans,"errors":errors,
                        "independent_stock_full_logits_sha256":sha(c.numpy().tobytes())})
    assert seen==targets
    metric={}
    for mode in ("packed","segmented","stock"):
        total=math.fsum(q[mode+"_nll"] for q in trace)
        metric[mode]={"total_nll":total,"valid_tokens":len(trace),"mean":total/len(trace),"ppl":math.exp(total/len(trace))}
    public={kind:asdict(adapter.score_plan(model,plan,execution=kind)) for kind in ("packed","segmented")}
    changes=mask_probe(model,adapter,plan.rows,packed)
    dl=changes["deltas"]
    maxlog=max(r["errors"]["segmented"]["max"] for r in objects)
    maxnll=max(abs(q["packed_nll"]-q["segmented_nll"]) for q in trace)
    maxi=max(r["errors"]["independent_stock"]["max"] for r in objects)
    checks={"packed_vs_segmented_all_active_logits":maxlog<=tol,"packed_vs_segmented_all_target_nll":maxnll<=tol,
            "packed_vs_independent_stock_active_logits":maxi<=tol,
            "public_sum_and_counts":all(v["valid_tokens"]==len(trace) and abs(v["total_nll"]-metric[k]["total_nll"])<=tol*len(trace) for k,v in public.items()),
            "neighbor_isolation":dl["neighbor"]["max"]<=tol,"causal_future":dl["future"]["max"]<=tol,
            "changed_own_positive":dl["changed_own"]["max"]>=.001,"pad_isolation":dl["pads"]["max"]<=tol and changes["padded_output_nonzeros"]==0,
            "wrong_public_padding_mask_detected":dl["wrong_neighbor"]["max"]>=.001 and changes["wrong_mask_nll_max"]>=.001,
            "public_3d_mask_rejected":all(str(v) in (changes["public_3d_mask_failure"] or "") for v in (39,39*39))}
    return {"lane":lane,"max_active_logit_abs_error":maxlog,"max_target_nll_abs_error":maxnll,
            "max_independent_stock_active_logit_abs_error":maxi,"rows":objects,"target_trace":trace,"summaries":metric,
            "public_score_plan":public,"mutations":changes,"checks":checks,"plan_manifest":plan.manifest}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("precision",choices=["fp64","fp32"])
    args=p.parse_args()
    out=args.output/args.precision
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    now=lambda:datetime.now(timezone.utc).isoformat()
    started=now()
    ts=time.perf_counter()
    modelroot=args.canonical/"artifacts/spec002-gpt2-checkpoint-20261122T050508Z"
    bind(modelroot/"acquisition.json",ACQ)
    acq=read(modelroot/"acquisition.json")
    modeldir=modelroot/"model"
    assert acq["revision"]==REV and acq["files"]["model.safetensors"]["sha256"]==WEIGHT
    for n,m in acq["files"].items():bind(modeldir/n,m["sha256"])
    fixture=read(HERE/"fixture.json")
    audit,tokens,tok=documents(fixture,args.canonical,modeldir,acq)
    good=args.precision=="fp64"
    adapter,src=(language_model_eval,sha(Path(language_model_eval.__file__).read_bytes())) if good else historical_fp32()
    dtype=torch.float64 if good else torch.float32
    model=transformers.GPT2LMHeadModel.from_pretrained(modeldir,local_files_only=True,torch_dtype=dtype,
                                                       use_safetensors=True,attn_implementation="eager").eval()
    assert next(model.parameters()).device.type=="cpu" and model.num_parameters()==124439808 and transformers.__version__=="4.51.3"
    tol=1e-9 if good else 2e-4
    results={}
    with torch.inference_mode():
        for lane in ("train","dev"):
            results[lane]=verify_split(model,adapter,fixture["cases"],audit,tokens,tok,lane,tol,out)
            write(out/(lane+".json"),results[lane])
            print(args.precision,lane,results[lane]["summaries"]["packed"],results[lane]["max_active_logit_abs_error"],flush=True)
    denied_fp32=None
    if not good:
        try:
            plan=le.make_plan(audit,"train",tok,{r["document_id"]:r["tokens"] for r in fixture["cases"] if r["lane"]=="train"},
                              context_tokens=12,stride=5,row_tokens=39)
            language_model_eval.row_logits(model,plan.rows[0],execution="packed")
        except ValueError as e:
            denied_fp32=str(e)
        assert "FP64" in (denied_fp32 or "")
    record={"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "dirty_tracked":subprocess.check_output(["git","status","--porcelain","-uno"],cwd=ROOT,text=True).strip(),
            "started":started,"finished":now(),"pid":os.getpid(),"wall_seconds":time.perf_counter()-ts,
            "precision":args.precision,"tau":tol,"checkpoint":WEIGHT,"fixture":sha((HERE/"fixture.json").read_bytes()),
            "adapter_sha256":src,"historical_implementation_commit":None if good else OLD_FP32,"production_fp32_error":denied_fp32,
            "torch":str(torch.__version__),"transformers":transformers.__version__,"threads":torch.get_num_threads(),
            "interop":torch.get_num_interop_threads(),"outcome":{k:v["checks"] for k,v in results.items()}}
    write(out/"run.json",record)
    if good and not all(all(v["checks"].values()) for v in results.values()):
        raise ValueError("FP64 failed a frozen criterion; see retained traces")


if __name__=="__main__":
    main()
