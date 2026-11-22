"""Read-only frozen GPT-2 head projection and sealed fit-geometry packet."""
import argparse
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false",
                  HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")

import numpy as np
import psutil

from geometry import EDGES, NATIVE, edge_distances_from_logits, hidden_distances, measure, probability_js

BATCHES=(10,34,52,73,94,115)
PROTOCOL="1d4efc18647db51534a61a1ca849a61d115c1af5"
CHECKPOINT_SHA="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
CFG_SHA="0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"
MODEL_REVISION="607a30d783dfa663caf39e06633721c8d4cfcd7e"
HIDDEN_COMMIT="a69940bce95e3c8dee7cd549c56710431d875689"
ENROLL_COMMIT="746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d"
OLD_DIR="handoff/language-minilm-v1/peer/fit-only-alternative"
SELECTED_DIR=OLD_DIR+"/selected-native-rows"
TAPE_SHA="d1aa7aa48c27d5069a8e93afee940cfaf2c6941166e95bd856e8ca57ab910d6e"


def need(cond,msg):
    if not cond:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):
            h.update(x)
    return h.hexdigest()


def blob(repo,commit,path):
    return subprocess.check_output(["git","-C",str(repo),"show",f"{commit}:{path}"])


def write(path,value):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(value,indent=2,allow_nan=False)+"\n")


def load_selected(repo):
    manifest_bytes=blob(repo,HIDDEN_COMMIT,SELECTED_DIR+"/manifest.json")
    manifest=json.loads(manifest_bytes)
    data=blob(repo,HIDDEN_COMMIT,SELECTED_DIR+"/"+manifest["archive_file"])
    enrollment_bytes=blob(repo,ENROLL_COMMIT,OLD_DIR+"/enrollment.json")
    registry_bytes=blob(repo,ENROLL_COMMIT,OLD_DIR+"/LOCAL-ARRAYS.json")
    enrollment=json.loads(enrollment_bytes)
    registry=json.loads(registry_bytes)["array_files"]
    need(sha(data)==manifest["archive_sha256"]=="2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460"
         and len(data)==manifest["archive_bytes"],"Hidden archive bytes changed")
    need(sha(enrollment_bytes)==manifest["enrollment_sha256"] and sha(registry_bytes)==manifest["source_registry_sha256"],
         "Unmatched authenticated source registries")
    need(enrollment["fit_lane"]=="train" and enrollment["student_seed"]==104729 and
         enrollment["fit_tape_sha256"]==TAPE_SHA and enrollment["teacher_weight_sha256_required"]==CHECKPOINT_SHA and
         enrollment["teacher_config_sha256"]==CFG_SHA,"Changed native role, fit tape or teacher")
    enroll={r["actual_zero_based"]:r for r in enrollment["batches"]}
    need(tuple(enroll)==BATCHES,"Unexpected prospective window IDs")
    teachers=[r for r in manifest["members"] if r["role"]=="teacher"]
    need(tuple(r["batch_index"] for r in teachers)==BATCHES,"Changed teacher member roster")
    seen_docs=set()
    windows=[]
    with ZipFile(BytesIO(data)) as z:
        for r in teachers:
            b=r["batch_index"]
            shell=enroll[b]
            w=shell["full_B4"][0]
            doc=w["document_id"]
            pos=shell["positions_row0"]
            key=shell["keys"]
            sm=shell["ids_attention_owned_sha256"]
            need(doc.startswith("wikitext2:train:") and doc not in seen_docs and w["epoch"]==0,
                 "Expected six disjoint fit articles")
            seen_docs.add(doc)
            need(tuple(map(tuple,shell["relative_pair_order"]))==NATIVE and pos==[63,84,105,126] and
                 w["first_owned"]==w["start"]+64 and w["end"]==w["start"]+128 and len(sm)==64,
                 "Changed first-B1 ownership or sparse occurrence map")
            expect_sample=f"0/{doc}/{w['start']}-{w['end']}"
            need(all(k["document_id"]==doc and k["sample_id"]==expect_sample and
                     k["offset"]==w["start"]+p and w["first_owned"]<=k["offset"]+1<w["end"] and
                     0<=k["token_id"]<50257 for p,k in zip(pos,key,strict=True)),
                 "Native owned causal predictors changed")
            need(registry[r["source_npz"]]=={"sha256":r["source_npz_sha256"],"bytes":r["source_npz_bytes"]} and
                 r["source_npz_key"]=="teacher_hidden","Wrong signed archived tensor identity")
            member=z.read(r["member"])
            need(sha(member)==r["member_sha256"] and len(member)==r["member_bytes"],"Selected teacher member changed")
            x=np.load(BytesIO(member),allow_pickle=False)
            need(x.shape==(4,768) and x.dtype==np.dtype("<f4") and x.flags.c_contiguous and np.isfinite(x).all(),
                 "Wrong teacher tensor role or dtype")
            need(sha(x.tobytes())==r["selected_raw_sha256"],"Hidden tensor digest differs")
            for i,m in enumerate(r["row_map"]):
                need((m["selected_row_index"],m["source_physical_window_index"],m["source_token_position"],m["source_key"])==
                     (i,0,pos[i],key[i]) and m["row_raw_sha256"]==sha(x[i].tobytes()) and m["row_raw_bytes"]==3072,
                      "One endpoint's hidden vector not aligned with original causal predictor")
            need(len(r["row_map"])==4,"Missing one teacher vector digest")
            windows.append((b,x,dict(sample=expect_sample,keys=key,positions=pos,
                                     original_ids_attention_owned_sha256=sm,
                                     hidden_sha256=r["selected_raw_sha256"],physical_row=0)))
    return windows,dict(source_commit=HIDDEN_COMMIT,archive_sha256=sha(data),manifest_sha256=sha(manifest_bytes),
                        enrollment_sha256=sha(enrollment_bytes),source_registry_sha256=sha(registry_bytes),
                        exposure="fit only; predictor inputs and masks, zero next-token labels",
                        fit_tape_sha256=TAPE_SHA,teacher_weights_sha256=CHECKPOINT_SHA)


def load_head(model,torch):
    from safetensors import safe_open
    config=model/"config.json"
    checkpoint=model/"model.safetensors"
    need(file_hash(config)==CFG_SHA,"Wrong pinned GPT-2 configuration")
    cfg=json.loads(config.read_bytes())
    vocab,width=cfg["vocab_size"],cfg["n_embd"]
    need((cfg["model_type"],cfg["architectures"],vocab,width,cfg.get("tie_word_embeddings",True))==
         ("gpt2",["GPT2LMHeadModel"],50257,768,True),"Unexpected native bias-free tied head identity")
    need(checkpoint.stat().st_size==548105171 and file_hash(checkpoint)==CHECKPOINT_SHA,
         "Wrong published teacher weight archive")
    with safe_open(checkpoint,framework="pt",device="cpu") as file:
        roster=set(file.keys())
        fitted=roster&{"transformer.wte.weight","wte.weight"}
        need(len(fitted)==1 and not roster&{"lm_head.bias","transformer.lm_head.bias"},
             "Expected one GPT-2 embedding matrix and a bias-free head")
        key=fitted.pop()
        head=file.get_tensor(key)
        aliases=roster&{"lm_head.weight","transformer.lm_head.weight"}
        need(len(aliases)<=1,"Ambiguous GPT-2 head aliases")
        for alias in aliases:
            need(torch.equal(file.get_tensor(alias),head),"Stored untied weights do not match teacher embedding")
        need(head.shape==(vocab,width) and head.dtype==torch.float32 and bool(torch.isfinite(head).all()),
             "Wrong tied head shape or weight precision")
    return head,dict(public_model="openai-community/gpt2",revision=MODEL_REVISION,checkpoint_sha256=CHECKPOINT_SHA,
                     config_sha256=CFG_SHA,head_tensor_key=key,explicit_aliases=sorted(aliases),
                     head_tensor_shape=[vocab,width],head_dtype=str(head.dtype),
                     method="native GPT2LMHeadModel bias-free tied Linear on authenticated ln_f rows")


def verify_fp32(teacher_hidden,distances,parity,torch):
    h=torch.from_numpy(teacher_hidden)
    bins=h.reshape(4,32,24).mean(dim=2)
    for variant in ("native_r1","row_l2_r1"):
        if variant=="native_r1":
            pooled=bins*(1/math.sqrt(32))
        else:
            pooled=torch.nn.functional.normalize(bins,p=2,dim=-1,eps=1e-12)
        delta=torch.stack([(pooled[i]-pooled[j]).reshape(8,4).sum(dim=0) for i,j in EDGES])
        actual=1-(.5*delta).cos().square().prod(dim=-1)
        error=float(np.max(abs(actual.numpy()-distances[variant])))
        need(error<=3e-6,"Historical native-kind FP32 forward disagrees with FP64")
        parity[variant]["native_operation_order_fp32_error"]=error


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--cache-only",action="store_true")
    args=p.parse_args()
    args.repo=args.repo.resolve()
    args.output=args.output.resolve()
    if args.cache_only and args.model is not None:
        p.error("cache-only opens no teacher checkpoint paths")
    if not args.cache_only and args.model is None:
        p.error("field mode requires the sealed teacher model directory")
    if args.model is not None:
        args.model=args.model.resolve()
        need(not args.output.is_relative_to(args.model),"Output must be separate from teacher weights")
    import torch

    proc=psutil.Process()
    need(args.cpu in proc.cpu_affinity(),"Assigned CPU unavailable")
    proc.cpu_affinity([args.cpu])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    try:
        windows,ids=load_selected(args.repo)
        stage1=time.perf_counter()
        evidence=[]
        if args.cache_only:
            for b,h,key in windows:
                distance,parity=hidden_distances(h,verify=b==BATCHES[0])
                if b==BATCHES[0]:
                    verify_fp32(h,distance,parity,torch)
                evidence.append(dict(batch_index=b,identity=key,
                                     dissimilarities={k:v.tolist() if v is not None else None for k,v in distance.items()},
                                     parity=parity))
            write(args.output/"cache-verification.json",dict(protocol=PROTOCOL,cache=ids,windows=evidence,
                  teacher_weight_loads=0,teacher_transformer_forwards=0,prediction_distributions_opened=0,
                  score_mode="hidden-only cache audit",wall_s=time.perf_counter()-started))
            return
        head,teacher=load_head(args.model,torch)
        setup=time.perf_counter()
        operators=[]
        logits={}
        fp32_cpu_times=[]
        for b,h,key in windows:
            tick=time.perf_counter()
            with torch.inference_mode():
                derived=torch.nn.functional.linear(torch.from_numpy(h),head).numpy()
            fp32_cpu_times.append(time.perf_counter()-tick)
            need(derived.shape==(4,50257) and derived.dtype==np.dtype("<f4") and np.isfinite(derived).all(),
                 "Unexpected vocabulary logits")
            js=edge_distances_from_logits(derived)
            dist,parity=hidden_distances(h,verify=b==BATCHES[0])
            if b==BATCHES[0]:
                verify_fp32(h,dist,parity,torch)
                err=float(np.max(abs(js-probability_js(derived))))
                need(err<=1e-12,"Independent probability JS reference differs")
                parity["max_abs_probability_js"]=err
            logits[f"logits-{b:03d}"]=derived
            operators.append((b,dist,js))
            row=dict(batch_index=b,identity=key,teacher_logits_sha256=sha(derived.tobytes()),
                     js_nats=js.tolist(),parity=parity,
                     dissimilarities={k:v.tolist() if v is not None else None for k,v in dist.items()})
            evidence.append(row)
            write(args.output/f"batch-{b:03d}.json",row)
        stats=measure(operators)
        with (args.output/"logits-fp32.npz").open("xb") as f:
            np.savez(f,**logits)
        need(not torch.cuda.is_initialized(),"CPU-only contract failed")
        write(args.output/"result.json",dict(protocol=PROTOCOL,cache=ids,teacher=teacher,batch_indices=BATCHES,
                     full_vocab_temperature=2.,natural_logarithms=True,edge_order=EDGES,distance_rows=evidence,
                     rank_statistics=stats,logits_archive_sha256=file_hash(args.output/"logits-fp32.npz"),
                     logits_raw_bytes=sum(x.nbytes for x in logits.values()),
                     cuda_initialized=False,head_calls=6,teacher_transformer_forwards=0,student_model_loads=0,
                     optimizer_updates=0,next_token_labels_opened=0,development_scores=0,
                     time_s=dict(verify_cache=stage1-started,teacher_source_and_head=setup-stage1,
                                 head_fp32_for_each_window=fp32_cpu_times,total=time.perf_counter()-started),
                     resource=dict(pid=proc.pid,cpu=proc.cpu_affinity(),math_threads=torch.get_num_threads(),
                                   process_peak_working_set_bytes=getattr(proc.memory_info(),"peak_wset",None),
                                   torch=torch.__version__,numpy=np.__version__)))
    except BaseException as error:
        write(args.output/"failure.json",dict(reason=str(error),type=type(error).__name__))
        raise


if __name__=="__main__":
    main()
