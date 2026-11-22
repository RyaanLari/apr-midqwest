"""Review-only optimizer replay plus independent relation values, gradients and endpoint statistics."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from .oracle import values,witness

ROOT=Path(__file__).resolve().parents[3]
PRODUCER="b7849b9fa8ba0a0b087b983b856549759e70e071"
ARMS={"dense":(0.,0.),"cap2":(0.,0.),"cap1":(1.,1.),"teacher_only":(0.,1.),
      "student_only":(1.,0.),"mix25":(.25,.25),"mix50":(.5,.5)}


def read(p):
    return json.loads(p.read_bytes())


def blob(path):
    return subprocess.check_output(["git","show",f"{PRODUCER}:{path}"],cwd=ROOT)


def training_import(output):
    snap=output/"verified-training-source"
    paths=["configs/experiments/apx002_p1.json","scripts/run_approximation_trials.py","research/evidence/vision-verified/MNIST.json"]
    paths+=subprocess.check_output(["git","ls-tree","-r","--name-only",PRODUCER,"src/qrkd"],cwd=ROOT,text=True).splitlines()
    for name in paths:
        target=snap/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(blob(name))
    sys.path.insert(0,str(snap/"src"))
    path=snap/"scripts/run_approximation_trials.py"
    spec=importlib.util.spec_from_file_location("checked_apx_data",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_vector(model,grad=False):
    return torch.cat([(p.grad if grad else p).detach().flatten() for p in model.parameters()])


def combined(f,p,k,w):
    if w==0: return values(f,p,k,False)
    if w==1: return values(f,p,k,True)
    return (1-w)*values(f,p,k,False)+w*values(f,p,k,True)


def oracle_probe(m,work,seed,entry,kernel,domain):
    net,_=work.initialize(seed)
    _,raw,s,t,pairs,_=work.batch(net,entry)
    assert s.requires_grad and not t.requires_grad
    checked={}
    for arm,(ws,wt) in ARMS.items():
        actual,ks,kt=m.evaluator.relation(s,t,pairs,kernel,arm)
        reference_s=combined(s,pairs,kernel,ws)
        reference_t=combined(t,pairs,kernel,wt)
        ref_loss=.5*((reference_s-reference_t)**2).mean()
        live=torch.autograd.grad(actual,raw,retain_graph=True)[0]
        gold=torch.autograd.grad(ref_loss,raw,retain_graph=True)[0]
        ev=float(max((ks-reference_s).abs().max().item(),(kt-reference_t).abs().max().item()))
        eg=(live-gold).abs().max().item()
        assert ev<2e-10 and eg<2e-6 and torch.linalg.vector_norm(gold)>0
        checked[arm]={"kernel_error":ev,"native_vjp_max_error":eg,"native_vjp_norm":float(gold.norm())}
    return checked


def train(m,work,domain,kernel,arm,seed,tape,raw,dense_first):
    expected=read(raw/f"{domain}.{seed}.{kernel}.{arm}.json")
    net,opt=work.initialize(seed)
    assert m.model_digest(net)==expected["init"]
    net.train()
    losses=[]
    states={}
    initial=None
    for i,entry in enumerate(tape[:expected["completed_steps"]],1):
        opt.zero_grad(set_to_none=True)
        base,native,s,t,pairs,_=work.batch(net,entry)
        assert not t.requires_grad and s.requires_grad
        loss,_,_=m.evaluator.relation(s,t,pairs,kernel,arm)
        if i==1:
            initial=cpu_vector(net)
            grad=torch.autograd.grad(loss,native,retain_graph=True)[0].detach().flatten()
        objective=base+.025*loss
        objective.backward()
        if i==1:
            total_grad=cpu_vector(net,True)
        opt.step()
        losses.append(abs(objective.item()-expected["updates"][i-1]["objective"]))
        if i==1:
            delta=cpu_vector(net)-initial
            grads={"adam_update":delta,"native_relation_vjp":grad,"objective_gradient":total_grad}
            if arm=="dense": dense_first.update(grads)
            actual={}
            for name,x in grads.items():
                ref=dense_first[name]
                num=(x.double()-ref.double()).norm().item()
                ratio=num/ref.double().norm().item()
                cosine=torch.nn.functional.cosine_similarity(x.double(),ref.double(),dim=0).item()
                official=expected["milestones"]["1"]["comparisons"][name]
                assert abs(ratio-official["relative"])<1e-9 and abs(cosine-official["cosine"])<1e-9
                actual[name]={"l2_difference":num,"relative":ratio,"cosine":cosine}
        key=str(i)
        if key in expected["milestones"]:
            measured=m.model_digest(net)
            assert measured==expected["milestones"][key]["fingerprint"],(domain,kernel,arm,i,measured)
            states[key]=measured
    assert max(losses)<1e-12 and m.model_digest(net)==expected["last_fingerprint"]
    final=work.evaluate(net)
    gold=expected["dev"][str(len(losses))]
    if domain=="vision":
        assert (final["correct"],final["examples"])==(gold["correct"],2048)
        endpoint={k:final[k] for k in ("correct","examples","development_ids_sha256")}
        assert all(p.grad is None and not p.requires_grad for p in work.teacher.parameters())
    else:
        assert final["tokens"]==552 and abs(final["nll_sum"]-gold["nll_sum"])<1e-8
        endpoint={k:final[k] for k in ("tokens","nll_sum","nll")}
    return {"full_steps":len(losses),"max_training_objective_error":max(losses),"initial":expected["init"],
            "verified_milestones":states,"first_gradient_and_step":actual,"verified_final":endpoint}


def main(canon,out):
    begin=time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=False)
    wr=witness()
    m=training_import(out)
    raw=canon/"artifacts/apx002-p1-20261122"
    data={}
    for domain,cl in (("vision",m.Vision),("language",m.Language)):
        work=cl(canon,out)
        seed=104729
        tape,ledger=work.schedule(seed)
        assert json.loads(json.dumps(ledger))==read(raw/f"{domain}.{seed}.tape.json")
        record=read(next(raw.glob(domain+".process-*.json")))
        assert json.loads(json.dumps(work.info))==record["inputs"]
        for kernel in ("f2","p1"):
            entry={"oracle":oracle_probe(m,work,seed,tape[0],kernel,domain)}
            df={}
            for arm in ("dense","cap1"):
                entry[arm]=train(m,work,domain,kernel,arm,seed,tape,raw,df)
            data[f"{domain}.{kernel}"]=entry
            print(domain,kernel,flush=True)
    result={"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"source":PRODUCER,
            "review_code":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "witness":wr,"results":data,"wall_seconds":time.perf_counter()-begin,"physical_gpu_seconds":0}
    (out/"trajectory.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("fresh_output",type=Path)
    a=p.parse_args()
    main(a.canonical,a.fresh_output)
