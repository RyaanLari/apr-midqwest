"""Independently exercise the release candidate on synthetic tensors and real CPU GradScaler."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import torch

CAL="57c5f4d2fb79903f8d24b22d64e7ad36cf69c6a6:workstreams/tensor_networks/language_strength_match/calibration.py"
OBS="bf16403b84b79136b4f1465c2b3e3d4bb12654f2:workstreams/experiments/language_minilm_recovery/amp_observer.py"
PROTOCOL="b2ff2088d7ec178fab0d56a4f5bf89c240ddebb0:research/protocols/W2-GMATCH-R1-registration.json"
ROOT="workstreams/experiments/language_strength_match/"
sha=lambda data:hashlib.sha256(data).hexdigest()
git=lambda p:subprocess.check_output(["git","show",p])


def load(ref,name):
    data=git(ref)
    m=types.ModuleType(name)
    m.__file__=ref.split(":",1)[1]
    sys.modules[name]=m
    exec(compile(data,ref,"exec"),m.__dict__)
    return m,sha(data)


def errors(f):
    try:f()
    except (ValueError,TypeError,OverflowError):return True
    return False


def integration(cal,fit,run,obs):
    anchors=[]
    source=[(1.,4.),(2.,1.),(3.,2.),(4.,2.)]
    steps=[{"step":j+1,"batch_sha256":str(j)} for j in range(4)]
    for j,(s,c) in enumerate(source):
        anchors.append({"anchor_index":j,"window_digest":str(j),"sparse_sq":s*s,"covered_sq":c*c})
    def candidate(a):
        return {**cal.fit_coefficient(a),"anchors":a}
    trial=candidate(anchors)
    exact=4*math.hypot(*(q[1] for q in source))/math.hypot(*(q[0] for q in source))
    assert math.isclose(trial["lambda_sparse"],exact,rel_tol=1e-14)
    assert errors(lambda:run.check_coefficient(trial,steps))== (exact>3.2)
    for lam in (.05,3.2,math.nextafter(.05,0),math.nextafter(3.2,4),0.5):
        rows=[{**a,"covered_sq":a["sparse_sq"]*(lam/4)**2} for a in anchors]
        sample=candidate(rows)
        sample["lambda_sparse"]=lam
        reject=errors(lambda:run.check_coefficient(sample,steps))
        assert reject == (lam<.05 or lam>3.2)
    for val in (0.,-2.,float("nan"),float("inf")):
        bad=[{**anchors[0],"sparse_sq":val},*anchors[1:]]
        assert errors(lambda:cal.fit_coefficient(bad))
    assert errors(lambda:cal.fit_coefficient(anchors[::-1]))
    assert errors(lambda:run.check_coefficient({**trial,"lambda_sparse":.6},steps[::-1]))

    # Preserve the open-source callback regression: JSON should normalize nested tuple shapes only.
    nested=[{"positions":(1,3),"pairs":[(0,1),(0,1)]}]
    transported=json.loads(json.dumps(nested))
    assert nested!=transported and run.canonical_rows(nested)==run.canonical_rows(transported)
    assert run.canonical_rows(nested)!=run.canonical_rows([{"positions":[1,3],"pairs":[[0,1]]}])
    import tempfile
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as example:
        folder=Path(example);path=folder/"calibration.json"
        value={**trial,"elapsed_synchronized_wall_s":.5,"four_anchor_fit_target_presentations":1087}
        def write(to,obj):to.write_bytes(json.dumps(obj,allow_nan=False).encode())
        try:run.seal_calibration(path,value,steps,write)
        except run.CalibrationIneligible as e:
            budget=types.SimpleNamespace(attempts=0,eval_attempted=0)
            disposition=run.report_ineligible(folder,budget,e)
            assert disposition["status"]=="ineligible" and disposition["scientific_fit_updates"]==0
            assert disposition["scored_targets"]==0 and disposition["physical_fit_attempts"]==0
            assert errors(lambda:run.report_ineligible(folder,types.SimpleNamespace(attempts=1,eval_attempted=0),e))
            (folder/run.ARM).mkdir()
            assert errors(lambda:run.report_ineligible(folder,budget,e))
        else:raise AssertionError("Out-of-range complete calibration was admitted")

    s=[torch.tensor([1.,-2.]),None,torch.tensor([3.])]
    c=[torch.tensor([-3.,1.]),torch.tensor([-1.]),None]
    b=[torch.tensor([2.,4.]),torch.tensor([5.]),torch.tensor([-2.])]
    gg=cal.geometry_from_gradients(b,s,c)
    assert [gg[k] for k in ("ordinary_sq","sparse_sq","covered_sq","dot_ordinary_sparse","dot_ordinary_covered","dot_sparse_covered")]==[49.,14.,11.,-12.,-7.,-5.]

    seen=0
    for success in range(128):
        for skip in range(5):
            phys=success+skip
            if skip==4:assert errors(lambda: fit.capacity(success,phys,skip))
            elif success==127:assert fit.capacity(success,phys,skip) is False
            else:assert fit.capacity(success,phys,skip) is True
            seen+=1
    assert errors(lambda:fit.capacity(126,131,3)) and errors(lambda:fit.capacity(128,128,0))

    torch.manual_seed(28)
    m=torch.nn.Module()
    m.transformer=torch.nn.Module()
    h=torch.nn.Module();h.attn=torch.nn.Module();h.attn.c_attn=torch.nn.Linear(2,1)
    m.transformer.h=torch.nn.ModuleList([h])
    t=torch.nn.Linear(2,1).requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    amp=torch.amp.GradScaler("cpu",init_scale=32)
    base=types.SimpleNamespace(torch=torch,digest=lambda obj:sha(json.dumps(obj,sort_keys=True).encode()))
    support={"keys":[{"test":"same"}],"pairs":[[0,1],[0,1]],"triples":[]}
    expect={"relation_sha256":base.digest(support),"pair_occurrences":2,"owned_targets":3}
    native=types.SimpleNamespace()
    fault=[False]
    def step(teacher,student,optim,scaler,*args):
        optim.zero_grad(set_to_none=True)
        loss=h.attn.c_attn(torch.rand(1,2)).square().sum()
        if fault[0]:loss=loss*torch.tensor(float("inf"))
        scaler.scale(loss).backward()
        old=scaler.get_scale()
        scaler.step(optim);scaler.update()
        return {"relation":support,"optimizer_applied":scaler.get_scale()>=old,"scale_before":old,"scale_after":scaler.get_scale(),"valid_targets":3}
    native.train_update=step
    def call():
        return fit.observed_step(base,native,obs,t,m,opt,amp,None,None,{"native_training":{"language":{}},"losses":{}},None,expect)[1]
    with ExitStack() as stack:
        for k in ("synchronize","memory_allocated","memory_reserved","reset_peak_memory_stats","max_memory_allocated","max_memory_reserved"):
            stack.enter_context(patch.object(torch.cuda,k,return_value=0))
        first=call()
        state0=[p.detach().clone() for p in m.parameters()]
        adam0=obs.optimizer_sha(torch,opt)
        rng=torch.get_rng_state().clone()
        fault[0]=True
        skipped=call()
        assert torch.equal(rng,torch.get_rng_state()) and obs.optimizer_sha(torch,opt)==adam0
        assert all(torch.equal(v,p) for v,p in zip(state0,m.parameters(),strict=True))
        fault[0]=False
        retry=call()
        assert obs.optimizer_sha(torch,opt)!=adam0
    assert [a["outcome"] for a in (first,skipped,retry)]==["applied","amp_skip","applied"]
    assert [a["optimizer_step_calls"] for a in (first,skipped,retry)]==[1,0,1]
    assert skipped["amp_before"]["scale"]==32 and skipped["amp_after"]["scale"]==16
    assert retry["adam_step_after"]==2
    return {"signed_tensor_gram":gg,"unequal_rss_lambda":exact,"inclusive_admission_endpoints":[.05,3.2],
            "valid_unadmitted_disposition":disposition,"tuple_list_callback_comparison_verified":True,"tested_capacity_histories":seen,"count_inconsistencies_rejected":2,
            "real_cpu_gradscaler":{"events":[first,skipped,retry],"skipped_model_adam_and_restored_rng_verified":True,
            "timing_calls":"GPU timing and memory instrumentation stubbed. The optimizer, GradScaler, callback and RNG are real CPU operations."}}


def main(source):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cal,hcal=load(CAL,"strength_cal")
    obs,hobs=load(OBS,"strength_observer")
    fit,hfit=load(source+":"+ROOT+"native_fit.py","native_fit")
    run,hrun=load(source+":"+ROOT+"run_gmatch.py","gmatch_scientific_runner")
    hs={"run_gmatch.py":hrun,"native_fit.py":hfit,"calibration.py":hcal,"protocol":sha(git(PROTOCOL))}
    assert run.OBSERVER==hobs and run.CALIBRATION_SHA==hcal and run.PROTOCOL_SHA==hs["protocol"]
    checked=integration(cal,fit,run,obs)
    return {"source_commit":source,"source_sha256":hs,"observer_sha256":hobs,"tests":checked}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source");p.add_argument("out",type=Path)
    a=p.parse_args();a.out.write_bytes((json.dumps(main(a.source),indent=2,allow_nan=False)+"\n").encode())
