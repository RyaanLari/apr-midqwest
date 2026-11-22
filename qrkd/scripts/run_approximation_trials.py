"""Run APX-002 paired fixed-dose development workloads on one CPU. See the preregistration."""
import time
START = time.perf_counter()

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

os.environ.update({k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")})
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"
os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
import psutil
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import qrkd
from qrkd import approximated_training as evaluator, baselines, feature_bank
from qrkd.training import model_digest

CFG=json.loads((ROOT/"configs/experiments/apx002_p1.json").read_bytes())
BANK_HASH="a4eec6e394ff536adbda792145ac19ce12b23f4046cd5517d19027bf6c1365d1"
TEACHER_HASH="1b293bd7464dcf29b25a7fea31b9df0d13670d679e82604c1818b5b1d700934e"
P=psutil.Process()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def write(path,value):
    tmp=path.with_suffix(path.suffix+".pending")
    tmp.write_text(json.dumps(value,indent=1,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def base_modules(out):
    # These shared helpers belong to a concurrent branch. Materialize verified Git objects
    # in run-local storage, without depending on another role's mutable working tree.
    package=out/"base_dependencies"
    package.mkdir(exist_ok=True)
    for name in ("comparative_design","comparative_vision","comparative_relations","comparative_vision_train"):
        src=f"src/qrkd/{name}.py"
        blob=git("show",CFG["base_tapes"]+":"+src)
        (package/(name+".py")).write_bytes(blob)
    qrkd.__path__.insert(0,str(package))
    return json.loads(git("show",CFG["base_tapes"]+":configs/experiments/base002_registration.json"))


class Vision:
    def __init__(self, canon, out):
        self.reg=base_modules(out)
        from qrkd import comparative_vision as cv, comparative_vision_train as tr
        self.cv,self.tr=cv,tr
        self.inputs=cv.official_train_inputs(canon/"data/vision",canon/"artifacts/proto001-group-ledger-v1/vision")
        checkpoint=canon/"artifacts/base002-comparative-teacher-mnist-d1/teacher.pt"
        assert feature_bank.sha256(checkpoint)==TEACHER_HASH
        self.teacher,receipt=cv.load_prepared_teacher(checkpoint,self.inputs,self.reg)
        self.info={"teacher_archive":TEACHER_HASH,"teacher_tensor":receipt["model_sha256"],
                   "inputs":self.inputs.provenance,"teacher_frozen":all(not p.requires_grad for p in self.teacher.parameters())}

    def schedule(self,seed):
        tape,ledger=self.tr.paired_schedule(self.inputs,self.reg,seed)
        return tape,ledger

    def initialize(self,seed):
        model=self.cv.initialized_student(self.reg["study_id"],seed)
        return model,torch.optim.Adam(model.parameters(),**self.cv.ADAM)

    def batch(self,model,entry):
        _,ids,draw=entry
        images,labels=self.inputs.data.batch(ids,"cpu",torch.float32)
        logits,tap=model.forward_features(images)
        with torch.no_grad():
            target,teacher=self.teacher.forward_features(images)
        ce=F.cross_entropy(logits,labels)
        kd=baselines.output_kd(logits,target,temperature=CFG["temperature"])
        # Group keys come from the same physical minibatch in each role. All four member
        # offsets are aligned, so native individual images remain the relation endpoints.
        pairs=torch.tensor([(4*i+k,4*j+k) for i,j in draw.quantum for k in range(4)])
        raw=tap.flatten(1)
        return .5*ce+.5*kd,raw,raw.double(),teacher.flatten(1).double(),pairs,{"ce":ce.item(),"kd":kd.item()}

    def evaluate(self,model):
        with torch.no_grad():
            return self.tr.evaluate(model,self.inputs,64)


class Language:
    def __init__(self,canon,out):
        from transformers import GPT2Config,GPT2LMHeadModel
        self.config_class,self.model_class=GPT2Config,GPT2LMHeadModel
        path=canon/"artifacts/BANK-001-B1-WIKITEXT-20261122-R2"
        bank=feature_bank.TrajectoryBank(path,expected_manifest_sha256=BANK_HASH)
        self.docs={}
        self.teacher_rows={}
        for name,purpose in (("fit","fit"),("validation","validate")):
            cell=bank.load(name,0,purpose=purpose)
            raw=path/(name+".prefixes.json")
            assert feature_bank.sha256(raw)==bank.manifest["files"][raw.name]["sha256"]
            docs=json.loads(raw.read_bytes())
            self.docs[name]=[record["prefix"] for record in docs]
            assert len(docs)==24 and all(len(p)==24 for p in self.docs[name])
            for i,doc in enumerate(docs):
                for j,t in enumerate(CFG["language_offsets"]):
                    row=cell.rows[i*8+j]
                    assert (row["document_id"],row["offset"],row["token_id"],row["next_token_id"])==(
                        doc["document_id"],t,doc["prefix"][t],doc["prefix"][t+1])
            self.teacher_rows[name]=torch.from_numpy(cell.teacher.copy()).reshape(len(docs),8,-1)
        self.info={"bank_manifest":BANK_HASH,"fit_prefixes":24,"validation_prefixes":24,
                   "teacher_tensor":bank.manifest["models"]["teacher"]["tensor_sha256"],
                   "teacher_frozen":True,"architecture":bank.manifest["models"]["student_0"]["architecture"]}

    def initialize(self,seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            config=self.config_class(vocab_size=50257,n_positions=64,n_layer=6,n_head=4,n_embd=64,
                        resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.,use_cache=False)
            config._attn_implementation="sdpa"
            model=self.model_class(config)
        return model,torch.optim.AdamW(model.parameters(),lr=CFG["language_lr"],weight_decay=CFG["language_weight_decay"])

    def schedule(self,seed):
        order=list(range(24))
        random.Random(seed).shuffle(order)
        rows=[order[2*i:2*i+2] for i in range(CFG["language_steps"])]
        ledger={"fit_doc_indices":rows,"fit_prefixes_sha256":digest(self.docs["fit"])}
        return rows,{"hash":digest(ledger),**ledger}

    def batch(self,model,entry):
        x=torch.tensor([self.docs["fit"][j] for j in entry])
        h=model.transformer(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
        scores=model.lm_head(h[:,:-1]).flatten(0,1)
        ce=F.cross_entropy(scores,x[:,1:].flatten())
        raw=h[:,CFG["language_offsets"]].reshape(16,64)
        teacher=self.teacher_rows["fit"][entry].reshape(16,-1)
        pairs=torch.tensor([(i,i+8) for i in range(8)]+[(i+8,i) for i in range(8)])
        return ce,raw,raw.double().reshape(16,32,-1).mean(-1),teacher.double().reshape(16,32,-1).mean(-1),pairs,{"ce":ce.item()}

    @torch.no_grad()
    def evaluate(self,model):
        model.eval()
        total=0.
        docs=self.docs["validation"]
        for i in range(0,len(docs),2):
            x=torch.tensor(docs[i:i+2])
            h=model.transformer(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
            logits=model.lm_head(h[:,:-1]).flatten(0,1)
            total+=F.cross_entropy(logits,x[:,1:].flatten(),reduction="none").double().sum().item()
        n=len(docs)*23
        return {"tokens":n,"nll_sum":total,"nll":total/n,"ppl":math.exp(total/n)}


def vector(model,gradient=False):
    parts=[p.grad if gradient else p for p in model.parameters()]
    return torch.cat([p.detach().flatten() for p in parts])


def compare(current,reference):
    x=current.detach().flatten().double()
    y=reference.detach().flatten().double()
    d=(x-y).norm().item()
    a,b=x.norm().item(),y.norm().item()
    return {"l2_difference":d,"norm":a,"reference_norm":b,"relative":d/b if b>1e-14 else None,
            "cosine":float(torch.dot(x,y)/(a*b)) if min(a,b)>1e-14 else None,
            "max_abs":(x-y).abs().max().item()}


def timed_eval(workload,model):
    start=time.perf_counter()
    cpu=time.process_time()
    record=workload.evaluate(model)
    model.train()
    return {**record,"wall":time.perf_counter()-start,"cpu":time.process_time()-cpu}


def trial(workload,domain,kernel,arm,seed,tape,references,initial,log):
    cold=time.perf_counter()
    model,optimizer=workload.initialize(seed)
    init_hash=model_digest(model)
    if initial[0] is None:
        initial[0]=init_hash
    assert init_hash==initial[0]
    count=CFG[domain+"_steps"] if arm in CFG["full_arms"] else CFG["short_steps"]
    milestones=CFG[domain+"_milestones"]
    evals=CFG[domain+"_validation_steps"]
    rec={"arm":arm,"kernel":kernel,"seed":seed,"domain":domain,"init":init_hash,
         "init_wall":time.perf_counter()-cold,"updates":[],"milestones":{},"dev":{},
         "status":"complete","intended_steps":count}
    rec["dev"]["0"]=timed_eval(workload,model)
    for step,entry in enumerate(tape[:count],1):
        milestone=step in milestones
        before=vector(model) if milestone else None
        ts=time.perf_counter()
        tc=time.process_time()
        optimizer.zero_grad(set_to_none=True)
        base,raw,student,teacher,pairs,terms=workload.batch(model,entry)
        try:
            value,ks,kt=evaluator.relation(student,teacher,pairs,kernel,arm,CFG["relative_gap"])
        except evaluator.CutoffBoundary as error:
            rec.update(status="unavailable_cutoff",cutoff={"step":step,"row":error.row,"cut":error.cut,
                       "relative_gap":error.gap,"pre_step":model_digest(model)})
            break
        diag_start=time.perf_counter()
        if step==1:
            raw_grad=torch.autograd.grad(value,raw,retain_graph=True)[0].detach().clone()
        diag_elapsed=time.perf_counter()-diag_start
        objective=base+CFG["lambda"]*value
        objective.backward()
        if step==1:
            diag_start=time.perf_counter()
            gradient=vector(model,True)
            diag_elapsed+=time.perf_counter()-diag_start
        if not math.isfinite(objective.item()) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                                        for p in model.parameters()):
            raise FloatingPointError("Nonfinite or missing student gradient")
        optimizer.step()
        row={"step":step,"wall":time.perf_counter()-ts,"cpu":time.process_time()-tc,
             "diagnostic_wall_included":diag_elapsed,"base_loss":base.item(),"relation_loss":value.item(),
             "objective":objective.item(),"pairs":len(pairs),"rss_bytes":P.memory_info().rss,**terms}
        rec["updates"].append(row)
        if milestone:
            now=vector(model)
            tensors={"weights":now,"adam_update":now-before}
            if step==1:
                tensors.update(native_relation_vjp=raw_grad,objective_gradient=gradient,
                               student_pairs=ks.detach(),teacher_pairs=kt.detach())
            if arm=="dense":
                references[step]={name:t.clone() for name,t in tensors.items()}
            metrics={name:compare(v,references[step][name]) for name,v in tensors.items()}
            rec["milestones"][str(step)]={"fingerprint":model_digest(model),"comparisons":metrics}
            del tensors,now,before
        if step in evals:
            rec["dev"][str(step)]=timed_eval(workload,model)
        if step==1:
            log({"domain":domain,"kernel":kernel,"arm":arm,"seed":seed,"event":"first_update",
                 "metrics":rec["milestones"]["1"]["comparisons"]["adam_update"]})
    if isinstance(workload,Vision):
        assert all(p.grad is None for p in workload.teacher.parameters())
    rec["completed_steps"]=len(rec["updates"])
    rec["last_fingerprint"]=model_digest(model)
    rec["process_peak_working_set"]=getattr(P.memory_info(),"peak_wset",None)
    return rec


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--domain",choices=["vision","language"],required=True)
    parser.add_argument("--canonical",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int, action="append")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    P.cpu_affinity([CFG["cpu"]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    info={"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"pid":P.pid,
          "commit":git("rev-parse","HEAD").decode().strip(),
          "dirty":git("status","--porcelain","--untracked-files=no").decode().splitlines(),
          "affinity":P.cpu_affinity(),"threads":torch.get_num_threads(),"interop":torch.get_num_interop_threads(),
          "torch":str(torch.__version__),"numpy":np.__version__,"cpu_only":True,"domain":args.domain,
          "config_sha":feature_bank.sha256(ROOT/"configs/experiments/apx002_p1.json"),
          "import_and_thread_setup_wall":time.perf_counter()-START}
    out=args.output
    def log(record):
        with (out/(args.domain+".events.jsonl")).open("a",encoding="utf8") as f:
            f.write(json.dumps({**record,"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})+"\n")
    setup=time.perf_counter()
    work=(Vision if args.domain=="vision" else Language)(args.canonical,out)
    info.update(setup_wall=time.perf_counter()-setup,inputs=work.info)
    write(out/(args.domain+f".process-{P.pid}.json"),info)
    seeds=args.seed or CFG[args.domain+"_seeds"]
    for seed in seeds:
        if seed not in CFG[args.domain+"_seeds"]:
            raise ValueError("Unregistered seed")
        tape,ledger=work.schedule(seed)
        write(out/f"{args.domain}.{seed}.tape.json",ledger)
        kernels=list(CFG["kernels"])
        if seeds.index(seed)%2:
            kernels.reverse()
        for kernel in kernels:
            arms=list(CFG["full_arms"][1:])
            if args.domain=="vision":
                arms+=CFG["short_arms"]
            random.Random(f"{args.domain}-{seed}-{kernel}").shuffle(arms)
            # Dense must precede in-memory paired references; all remaining order is balanced by randomization.
            initial,references=[None],{}
            for arm in ["dense"]+arms:
                path=out/f"{args.domain}.{seed}.{kernel}.{arm}.json"
                if path.exists():
                    raise FileExistsError("Archive prior complete attempt before replaying this seed: "+str(path))
                result=trial(work,args.domain,kernel,arm,seed,tape,references,initial,log)
                result.update(tape_hash=ledger["hash"],pid=P.pid,commit=info["commit"])
                write(path,result)
                log({"event":"finished_arm","domain":args.domain,"seed":seed,"kernel":kernel,
                     "arm":arm,"completed":result["completed_steps"],"status":result["status"]})
                gc.collect()
        print(f"Completed {args.domain} paired seed {seed}",flush=True)


if __name__=="__main__":
    main()
