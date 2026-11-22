"""Materialize a frozen MNIST or WikiText-2 trajectory bank on one CPU thread."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

import numpy as np
import torch
from qrkd import feature_bank as fb
from qrkd.training import model_digest
from qrkd.vision_models import build_vision_model


CONFIG = ROOT/"configs/experiments/bank001_b1.json"
PROTOCOL = ROOT/"research/protocols/BANK-001-B1.md"
SPLITS = ("fit", "validation", "late")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rank(salt, domain, key):
    return hashlib.sha256(f"{salt}/{domain}/{key}".encode()).digest()


def bind(path, expected):
    if fb.sha256(path) != expected:
        raise ValueError(f"Pinned bytes differ at {path}")


def cohort_files(out, split, rows, c):
    path = out/f"{split}.rows.json"
    fb.write_json(path, rows)
    pairs = fb.draw_pairs(len(rows), c["pair_counts"][split], c["pair_seeds"][split])
    pair_path = out/f"{split}.pairs.npy"
    np.save(pair_path, pairs, allow_pickle=False)
    return {"rows":path.name, "count":len(rows), "pairs":pair_path.name, "pair_count":len(pairs),
            "pair_seed":c["pair_seeds"][split], "ordered_key_sha256":fb.ids_digest(r["key"] for r in rows),
            "group_hashes":sorted({hashlib.sha256(r["group_id"].encode()).hexdigest() for r in rows}),
            "teacher":f"{split}.teacher.npz", "students":{}}


def capture(out, c, cohorts, rows, role, step, encode):
    for cohort, record in cohorts.items():
        if role == "student" and step not in c["steps"][:{"fit":1,"validation":2,"late":3}[cohort]]:
            continue
        r = rows[cohort]
        name = record["teacher"] if role == "teacher" else f"{cohort}.student_{step:03d}.npz"
        if role == "student":
            record["students"][str(step)] = name
        values = encode(cohort, r)
        fb.write_capture(out/name, values, [row["key"] for row in r])


def vision(args, c, out):
    cfg = c["vision"]
    retained = read(ROOT/"research/evidence/retained/train-001-t1-mnist-fixed.json")["files"]
    for name in ("dataset.json","teacher.pt","checkpoints.jsonl",*[f"student_{s:06d}.pt" for s in cfg["steps"]]):
        bind(args.trajectory/name, retained[name]["sha256"])
    inventory = read(args.trajectory/"dataset.json")
    for name, meta in inventory["files"].items():
        bind(args.vision_root/name, meta["sha256"])
    raw = args.vision_root/"MNIST/raw"
    images = np.memmap(raw/"train-images-idx3-ubyte",mode="r",dtype="u1",offset=16,shape=(60000,28,28))
    labels = np.memmap(raw/"train-labels-idx1-ubyte",mode="r",dtype="u1",offset=8,shape=(60000,))
    exclude = set(inventory["train"]) | set(inventory["dev"])
    seen = {hashlib.sha256(images[i].tobytes()).digest() for i in exclude}
    eligible = sorted((i for i in range(len(images)) if i not in exclude),key=lambda i:rank(c["salt"],"MNIST",i))
    chosen = []
    for i in eligible:
        pixel_hash = hashlib.sha256(images[i].tobytes()).digest()
        if pixel_hash not in seen:
            chosen.append(i)
            seen.add(pixel_hash)
        if len(chosen) == sum(cfg[s] for s in SPLITS):
            break
    start = 0
    rows, cohorts = {}, {}
    for split in SPLITS:
        group = sorted(chosen[start:start+cfg[split]])
        start += cfg[split]
        rows[split] = []
        for i in group:
            group_id = f"mnist/train/{i:05d}"
            rows[split].append({"key":f"{group_id}/{cfg['view']}","group_id":group_id,"official_split":"train",
                                "idx":i,"label":int(labels[i]),"valid":True,"view":cfg["view"],
                                "pixel_sha256":hashlib.sha256(images[i].tobytes()).hexdigest()})
        cohorts[split] = cohort_files(out,split,rows[split],c)
    batches = []
    for seed in c["d1_seeds"]:
        pool = sorted(r["key"] for r in rows["validation"])
        random.Random(seed).shuffle(pool)
        ids = pool[:c["d1_batch_size"]]
        lookup = {r["key"]:r["label"] for r in rows["validation"]}
        eq = {lookup[a] == lookup[b] for j,a in enumerate(ids) for b in ids[j+1:]}
        batches.append({"seed":seed,"ordered_keys":ids,"ordered_key_sha256":fb.ids_digest(ids),
                        "class_equality_nonconstant":len(eq)==2})
    assert len(set(key for b in batches for key in b["ordered_keys"]))==72
    fb.write_json(out/"development_draws.json",batches)
    model_records, costs = {}, {}
    previous = []
    for role, step in [("teacher",24),*(("student",s) for s in cfg["steps"])]:
        name = "teacher.pt" if role == "teacher" else f"student_{step:06d}.pt"
        checkpoint = torch.load(args.trajectory/name,map_location="cpu",weights_only=True)
        model = build_vision_model("mnist",role).requires_grad_(False).eval()
        model.load_state_dict(checkpoint["state" if role=="teacher" else "model"])
        fingerprint = model_digest(model)
        key = role if role=="teacher" else f"student_{step}"
        model_records[key] = {"checkpoint":name,"checkpoint_sha256":retained[name]["sha256"],
                              "tensor_sha256":fingerprint,"architecture":model.architecture_id,
                              "layer":model.feature_layer,"grid":model.grid_id}
        if role=="teacher":
            assert fingerprint==checkpoint["fingerprint"]
        else:
            logged = [json.loads(line) for line in (args.trajectory/"checkpoints.jsonl").read_text().splitlines()]
            assert fingerprint==next(x["model_fingerprint"] for x in logged if x["step"]==step)
            previous.append(fingerprint)
        costs[key] = {"model_input_images":0,"forward_batches":0}
        def encode(cohort, records):
            blocks = []
            for start in range(0,len(records),32):
                ids = [rec["idx"] for rec in records[start:start+32]]
                x = torch.tensor(images[ids],dtype=torch.float32).unsqueeze(1)/255
                with torch.inference_mode():
                    _, hidden = model.forward_features(x)
                blocks.append(hidden.numpy())
                costs[key]["model_input_images"] += len(ids)
                costs[key]["forward_batches"] += 1
            return np.concatenate(blocks)
        capture(out,cfg,cohorts,rows,role,step,encode)
    assert len(set(previous))==3
    return {"data":"MNIST","cohorts":cohorts,"steps":cfg["steps"],"feature_shapes":{"teacher":[12,4,4],"student":[12,4,4]},
            "axes":"N,C,H,W","input_normalization":"uint8/255; no augmentation","feature_normalization":"none after trunk.relu3",
            "source_files":inventory["files"],"excluded_prior_train_and_dev_ids":len(exclude),
            "source_trajectory_run":"train-001-t1-mnist-fixed","source_dataset_manifest_sha256":retained["dataset.json"]["sha256"],
            "models":model_records,"costs":costs,"d1_batches":"development_draws.json","label_oracle":"official IDX class lookup per sampled identity"}


def language(args, c, out):
    from run_language_distillation import verified_sources
    from qrkd.language_eval import canonical_text
    from qrkd.language_training import seed_run
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = c["language"]
    seed_run(cfg["student"]["seed"])
    train_file, tokenizer, identity = verified_sources(args.model,args.language,cfg["corpus"])
    corpus_meta = read(args.language/"manifest.json")["corpora"][cfg["corpus"]]
    dev_meta = corpus_meta["prepared_splits"]["dev"]
    dev_file = args.language/"prepared"/dev_meta["path"]
    bind(dev_file,dev_meta["sha256"])
    pool, seen_ids, seen_groups = {}, set(), {}
    for split, path in (("train",train_file),("dev",dev_file)):
        by_text = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                expected_tag = "validation" if split == "dev" else "train"
                if row["split"] != expected_tag or row["document_id"] in seen_ids:
                    raise ValueError("Duplicate document ID or unexpected source split")
                seen_ids.add(row["document_id"])
                text = canonical_text(row["text"])
                if not text.strip():
                    continue
                digest = hashlib.sha256(text.encode()).hexdigest()
                if row["source_group"] in seen_groups and seen_groups[row["source_group"]] != split:
                    raise ValueError("Shared document source group across splits")
                seen_groups[row["source_group"]] = split
                if digest not in by_text or row["document_id"] < by_text[digest]["document_id"]:
                    by_text[digest] = {**row, "text":text, "text_sha256":digest}
        pool[split] = by_text
    if pool["train"].keys() & pool["dev"].keys():
        raise ValueError("Shared canonical text across train and development")
    selected = {}
    for split, needs in (("train",(("trajectory",cfg["training_docs"]),("fit",cfg["fit_docs"]))),
                         ("dev",(("validation",cfg["validation_docs"]),("late",cfg["late_docs"])))):
        docs = sorted(pool[split].values(),key=lambda row:rank(c["salt"],"WikiText2/"+split,row["document_id"]))
        groups = set()
        eligible = []
        for d in docs:
            if d["source_group"] in groups:
                continue
            token_ids = tokenizer.encode(d["text"],add_special_tokens=False).ids
            if len(token_ids)<cfg["first_tokens"]:
                continue
            groups.add(d["source_group"])
            eligible.append({k:v for k,v in d.items() if k!="text"} |
                            {"prefix":token_ids[:cfg["first_tokens"]],"doc_tokens":len(token_ids)})
            if len(eligible)==sum(n for _,n in needs):
                break
        if len(eligible)!=sum(n for _,n in needs):
            raise ValueError("Insufficient distinct eligible real documents")
        start=0
        for name,n in needs:
            selected[name]=eligible[start:start+n]
            start+=n
    assert len({row["source_group"] for values in selected.values() for row in values}) == sum(len(v) for v in selected.values())
    for name, group in selected.items():
        fb.write_json(out/f"{name}.prefixes.json",[dict(d,attention_mask=[True]*cfg["first_tokens"]) for d in group])
    rows, cohorts = {}, {}
    for name in SPLITS:
        rr=[]
        for d in selected[name]:
            for pos in cfg["token_offsets"]:
                token = d["prefix"][pos]
                key=json.dumps(["prefix0-24",d["document_id"],pos,token],ensure_ascii=False,separators=(",",":"))
                rr.append({"key":key,"group_id":d["source_group"],"official_split":d["split"],
                           "document_id":d["document_id"],"window_start":0,"window_end":cfg["first_tokens"],
                           "offset":pos,"token_id":token,"next_token_id":d["prefix"][pos+1],"valid":True})
        rows[name]=rr
        cohorts[name]=cohort_files(out,name,rr,c)
    teacher=GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True,use_safetensors=True,
                                            torch_dtype=torch.float32,attn_implementation="sdpa").requires_grad_(False).eval()
    spec=cfg["student"]
    config=GPT2Config(vocab_size=teacher.config.vocab_size,n_positions=spec["n_positions"],n_layer=spec["n_layer"],
                      n_head=spec["n_head"],n_embd=spec["n_embd"],use_cache=False,resid_pdrop=0,embd_pdrop=0,attn_pdrop=0,
                      bos_token_id=teacher.config.bos_token_id,eos_token_id=teacher.config.eos_token_id)
    config._attn_implementation="sdpa"
    seed_run(spec["seed"])
    student=GPT2LMHeadModel(config)
    tr=cfg["train"]
    optimizer=torch.optim.AdamW(student.parameters(),lr=tr["lr"],weight_decay=tr["weight_decay"],foreach=False)
    costs, models={},{}
    def capture_model(model,role,step):
        model.eval()
        label=role if role=="teacher" else f"student_{step}"
        costs[label]={"captured_prefixes":0,"captured_input_tokens":0,"stored_hidden_rows":0,"forward_batches":0}
        def encode(name, records):
            result=[]
            for start in range(0,len(selected[name]),4):
                batch = selected[name][start:start+4]
                x=torch.tensor([d["prefix"] for d in batch])
                with torch.inference_mode():
                    h=model.transformer(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                                        return_dict=True).last_hidden_state
                result.append(h[:,cfg["token_offsets"],:].reshape(-1,h.shape[-1]).numpy())
                cost=costs[label]
                cost["captured_prefixes"]+=len(batch)
                cost["captured_input_tokens"]+=x.numel()
                cost["stored_hidden_rows"]+=len(batch)*len(cfg["token_offsets"])
                cost["forward_batches"]+=1
            return np.concatenate(result)
        capture(out,cfg,cohorts,rows,role,step,encode)
        models[label]={"layer":cfg["layer"],"tensor_sha256":model_digest(model),"weights_updated_through":step}
        if role=="student":
            filename=f"student_{step:03d}.pt"
            torch.save(model.state_dict(),out/filename)
            models[label].update(checkpoint=filename,checkpoint_sha256=fb.sha256(out/filename),architecture=spec)
        else:
            acquisition=read(args.model.parent/"acquisition.json")
            models[label].update(checkpoint="model.safetensors",checkpoint_sha256=acquisition["files"]["model.safetensors"]["sha256"],
                                 model_id=identity["model"],revision=identity["revision"])
    capture_model(teacher,"teacher",None)
    capture_model(student,"student",0)
    events=[]
    for step in range(1,cfg["steps"][-1]+1):
        group=selected["trajectory"][(step-1)*2:step*2]
        x=torch.tensor([d["prefix"] for d in group])
        y=x[:,1:].flatten()
        with torch.no_grad():
            t=teacher(x,use_cache=False).logits[:,:-1,:].reshape(len(y),-1)
        student.train()
        s=student(x,use_cache=False).logits[:,:-1,:].reshape(len(y),-1)
        from qrkd.baselines import task_cross_entropy,output_kd
        ce=task_cross_entropy(s,y)
        kd=output_kd(s,t,temperature=tr["temperature"])
        loss=ce*tr["ce_weight"]+kd*tr["kd_weight"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        events.append({"step":step,"document_ids":[d["document_id"] for d in group],"valid_targets":len(y),
                       "ce_mean":float(ce.detach()),"kd_mean":float(kd.detach())})
        if step in cfg["steps"]:
            capture_model(student,"student",step)
    assert len({models[f"student_{s}"]["tensor_sha256"] for s in cfg["steps"]})==3
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    fb.write_json(out/"trajectory.json",events)
    costs["trajectory_training"]={"optimizer_steps":len(events),"frozen_teacher_prefixes":8,"student_prefixes":8,
                                  "input_tokens_each_model":192,"valid_prediction_rows_each_model":sum(r["valid_targets"] for r in events),
                                  "vocab_size":teacher.config.vocab_size,"full_head_logits_each_model":192*teacher.config.vocab_size}
    return {"data":"WikiText2","cohorts":cohorts,"steps":cfg["steps"],"feature_shapes":{"teacher":[768],"student":[64]},
            "axes":"N,D","input_normalization":"canonical text; pinned BPE, no BOS/EOS, identical 24-token unpadded prefixes",
            "feature_normalization":"none after native final layer norm","models":models,"costs":costs,
            "source_identity":identity,"prepared_dev_sha256":dev_meta["sha256"],
            "label_oracle":"next token already present in same input prefix; no external labels",
            "student_training_recipe":cfg["train"],"training_stream":"trajectory.prefixes.json","events":"trajectory.json"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality",choices=["mnist","language"])
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--trajectory",type=Path)
    parser.add_argument("--vision-root",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--language",type=Path)
    args=parser.parse_args()
    import subprocess
    dirty=subprocess.check_output(["git","status","--porcelain"],text=True).strip()
    if dirty:
        raise ValueError("Feature capture requires an identifiable clean input commit")
    if args.modality=="mnist" and None in (args.trajectory,args.vision_root):
        parser.error("MNIST requires --trajectory and --vision-root")
    if args.modality=="language" and None in (args.model,args.language):
        parser.error("WikiText-2 requires --model and --language")
    c=read(CONFIG)
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    import psutil
    process=psutil.Process()
    if hasattr(process,"cpu_affinity") and 3 in process.cpu_affinity():
        process.cpu_affinity([3])
    start=datetime.now(timezone.utc)
    wall,cpu=time.perf_counter(),time.process_time()
    result=(vision if args.modality=="mnist" else language)(args,c,args.output)
    files={p.name:{"bytes":p.stat().st_size,"sha256":fb.sha256(p)} for p in sorted(args.output.iterdir())}
    result.update(schema=fb.SCHEMA,protocol=c["protocol"],questions=["C04","D03"],files=files,
                  capture_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),dirty=dirty,
                  modality=args.modality,run_id=args.output.name,command=[sys.executable,"-B","-X","utf8",*sys.argv],
                  config_sha256=fb.sha256(CONFIG),protocol_sha256=fb.sha256(PROTOCOL),started_utc=start.isoformat(),
                  finished_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),elapsed_wall_s=time.perf_counter()-wall,
                  process_cpu_s=time.process_time()-cpu,device="cpu",numerical_threads=1,torch=str(torch.__version__),
                  python=sys.version,numpy=np.__version__,platform=platform.platform(),kernel_oracle_calls=0,
                  gradient_oracle_calls=0,physical_shots=0,measured_peak_memory=None)
    fb.write_json(args.output/"manifest.json",result)
    print(json.dumps({"run":args.output.name,"manifest_sha256":fb.sha256(args.output/"manifest.json"),
                      "rows":{k:v["count"] for k,v in result["cohorts"].items()},"wall_s":result["elapsed_wall_s"]}))


if __name__=="__main__":
    main()
