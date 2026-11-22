"""Paired CPU learning under measured-observation gradient simulations."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import dense, physical_sampling, sampled_training as sampled
from qrkd.cli import git_info, read_json, sha256, write_json
from qrkd.training import model_digest
from qrkd.training_io import atomic_save, read_checkpoint
from qrkd.instrumentation_resources import peak_process_memory

CONFIG = ROOT/"configs/experiments/shot002_t1.json"
PROTOCOL = ROOT/"research/protocols/SHOT-002-T1.md"
APX_SOURCE = ROOT/"scripts/run_approximation_trials.py"
APX_PIN = "b7849b9fa8ba0a0b087b983b856549759e70e071"
SPEC = dense.KernelSpec(4,1,"first_wire_hs")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def view_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def apx_workloads():
    relative = APX_SOURCE.relative_to(ROOT).as_posix()
    actual = APX_SOURCE.read_bytes().replace(b"\r\n",b"\n")
    baseline = subprocess.check_output(["git","show",f"{APX_PIN}:{relative}"],cwd=ROOT,timeout=20)
    if actual != baseline:
        raise ValueError("The exact APX training workload source changed.")
    spec=importlib.util.spec_from_file_location("shot002_apx_workloads",APX_SOURCE)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def direct(student, teacher, pairs):
    with torch.no_grad():
        kt = dense.pair_values(teacher,pairs,SPEC).values
    ks = dense.pair_values(student,pairs,SPEC).values
    return torch.nn.functional.huber_loss(ks,kt,delta=1)


def check_equivalence(conf):
    torch.manual_seed(312842)
    x = (torch.randn((4,12),dtype=torch.float64)*.29).requires_grad_()
    y = torch.randn((4,16),dtype=torch.float64)*.18
    pairs = torch.tensor([[2,0],[1,1],[0,2],[3,1],[2,0]])
    angles,teacher = sampled.grouped_angles(x),sampled.grouped_angles(y)
    a,t = angles.detach().numpy(),teacher.numpy()
    tape = physical_sampling.make_tape(a,t,pairs.numpy(),"first_wire_hs",1)
    ref = physical_sampling.exact(tape)
    witness = sampled.SampledRelation(float(ref["loss"][0]),ref["gradient"][0],ref["student"][0],
                                      ref["teacher"][0],a)
    injected = sampled.connect(angles,witness)
    reference = direct(x,y,pairs)
    ref_grad, = torch.autograd.grad(reference,x,retain_graph=True)
    grad, = torch.autograd.grad(injected,x,retain_graph=True)
    errors={"loss_abs":float((injected-reference).detach().abs()),"native_vjp_abs":float((grad-ref_grad).abs().max())}
    if errors["loss_abs"]>conf["tolerance"]["loss"] or errors["native_vjp_abs"]>conf["tolerance"]["angle_vjp"]:
        raise ValueError("Ideal injected measurement disagrees with the live dense reference.")
    fresh=sampled.Sampler(64,"physical")
    target=sampled.Sampler(64,"physical","target")
    both=sampled.Sampler(64,"physical","both")
    key=("teacher-id","matched-ordered-view")
    control=[]
    for estimator in (fresh,target,both):
        loss,cost=estimator.forward(x,y,pairs,key=key,student_seed=17,teacher_seed=19)
        g,=torch.autograd.grad(loss,x,retain_graph=True)
        if not torch.isfinite(g).all() or g.norm() <= 1e-8:
            raise ValueError("Physical sampled loss failed to produce a live derivative.")
        control.append((float(loss.detach()),g))
        x2=(x.detach()+.03).requires_grad_()
        new,c=estimator.forward(x2,y,pairs,key=key,student_seed=23,teacher_seed=29)
        g2,=torch.autograd.grad(new,x2)
        if estimator.reuse=="target" and (c["teacher_settings"]!=0 or c["student_settings"]==0):
            raise ValueError("Target-only cache did not execute a fresh student measurement.")
        if estimator.reuse=="both" and (c["student_settings"]!=0 or c["teacher_settings"]!=0 or
            c["angle_drift_l2"]==0 or not torch.equal(g,g2)):
            raise ValueError("Stale student gradient did not inject its archived value on reuse.")
    assert all(c[0]==control[0][0] and torch.equal(c[1],control[0][1]) for c in control)
    try:
        fresh.forward(x.detach(),y,pairs,key=key,student_seed=17,teacher_seed=19)
    except ValueError:
        rejected=True
    else:
        raise ValueError("Detached student sentinel was accepted.")
    errors.update(detached_student_rejected=rejected,sampled_gradient_norm=float(control[0][1].norm()),
                  cache_first_pass_identical=True,repeated_and_diagonal_occurrences=True)
    return errors


def vectors(model, *, grad=False):
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).detach().flatten()
                      if grad else p.detach().flatten() for p in model.parameters()])


def compare(value, reference):
    value,reference = value.double(),reference.double()
    norm=float(reference.norm())
    difference=float((value-reference).norm())
    denom=float(value.norm())*norm
    return {"absolute_l2":difference,"relative_l2":difference/norm if norm>1e-14 else None,
            "cosine":float(torch.dot(value,reference))/denom if denom>1e-28 else None,
            "max_abs":float((value-reference).abs().max()),"reference_norm":norm}


def plan(workload,seed,block):
    tape,ledger=workload.schedule(seed)
    if block>1:
        tape=[entry for entry in tape[:len(tape)//block] for _ in range(block)]
        ledger={"parent_tape_sha256":ledger["hash"],"repeat_block":block,"steps":len(tape),
                "hash":view_hash([ledger["hash"],block,len(tape)])}
    return tape,ledger


def trial(workload,conf,domain,lane,seed,arm,q,tape,ledger,output,reference,deadline):
    directory=output/f"{lane}--{seed}--{arm}"
    directory.mkdir(exist_ok=True)
    endpoint=directory/"receipt.json"
    latest=directory/"latest.pt"
    if endpoint.is_file():
        receipt=read_json(endpoint)
        if receipt["status"]=="complete":
            if sha256(latest)!=receipt["checkpoint_sha256"]:
                raise ValueError("Previously completed checkpoint digest differs.")
            return receipt
    begin,start_cpu=time.perf_counter(),time.process_time()
    started=utc()
    model,optimizer=workload.initialize(seed)
    initial=model_digest(model)
    key={"domain":domain,"lane":lane,"seed":seed,"arm":arm,"q":q,"config":sha256(CONFIG),"tape":ledger["hash"],
         "initial":initial}
    identity=view_hash(key)
    history,first,start_step=[],None,0
    if latest.is_file():
        saved=read_checkpoint(latest)
        if saved["identity"]!=identity:
            raise ValueError("Resume identity changed.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history,first,start_step=saved["history"],saved["first"],saved["step"]
    if arm!="exact":
        exact_start=read_checkpoint(reference)
        if exact_start["initial"]!=initial or exact_start["tape"]!=ledger["hash"]:
            raise ValueError("Paired first-step state/tape differs.")
    else:
        exact_start=None
    if q is None:
        sampler=None
    else:
        sampler=sampled.Sampler(q,"gaussian" if arm.startswith("gaussian") else "physical",
                               "target" if arm=="target_cache" else "both" if arm=="both_stale" else "none")
    block_size=1 if lane=="primary" else conf["cache"]["updates_per_key"]
    trace=directory/f"updates-{os.getpid()}.jsonl"
    error=None
    state="running"
    step=start_step
    check_seconds=0
    def checkpoint():
        atomic_save(latest,{"identity":identity,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                            "history":history,"first":first,"step":step})
    try:
        with trace.open("a",encoding="utf8") as log:
            for idx in range(start_step,len(tape)):
                if time.monotonic()>=deadline and idx%block_size==0:
                    state="checkpointed"
                    checkpoint()
                    break
                model.train()
                tick,ctick=time.perf_counter(),time.process_time()
                base,raw,s,t,pairs,extra=workload.batch(model,tape[idx])
                optimizer.zero_grad(set_to_none=True)
                if arm=="anchor":
                    relation=base.new_zeros(())
                    cost={}
                elif arm=="exact":
                    relation=direct(s,t,pairs)
                    cost={}
                else:
                    seed_s=sampled.make_seed("SHOT002",domain,lane,seed,idx,q,"student")
                    seed_t=sampled.make_seed("SHOT002",domain,lane,seed,idx,q,"teacher")
                    relation,cost=sampler.forward(s,t.detach(),pairs,key=(workload.info["teacher_tensor"],ledger["hash"],idx//block_size),
                                                  student_seed=seed_s,teacher_seed=seed_t)
                loss=base+conf["lambda"]*relation
                probe_seconds=0.
                if idx==0:
                    probe=time.perf_counter()
                    raw_g=torch.zeros_like(raw) if arm=="anchor" else torch.autograd.grad(relation,raw,retain_graph=True)[0]
                    before=vectors(model)
                    probe_seconds+=time.perf_counter()-probe
                loss.backward()
                finite=bool(torch.isfinite(loss)) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                                        for p in model.parameters())
                if not finite:
                    raise FloatingPointError("Nonfinite loss/gradient or skipped student parameter.")
                if domain=="mnist" and any(p.grad is not None or p.requires_grad for p in workload.teacher.parameters()):
                    raise ValueError("Live teacher gradient attempted.")
                if idx==0:
                    probe=time.perf_counter()
                    parameter_g=vectors(model,grad=True)
                    probe_seconds+=time.perf_counter()-probe
                optimizer.step()
                if idx==0:
                    probe=time.perf_counter()
                    change=vectors(model)-before
                    if arm=="exact":
                        atomic_save(reference,{"initial":initial,"tape":ledger["hash"],"gradient":parameter_g,
                                               "update":change,"native_gradient":raw_g.detach()})
                    else:
                        first={"parameter":compare(parameter_g,exact_start["gradient"]),
                               "optimizer_update":compare(change,exact_start["update"]),
                               "native_feature":compare(raw_g.detach().flatten(),exact_start["native_gradient"].flatten())}
                    if first is None:
                        first={"native_norm":float(raw_g.norm()),"parameter_grad_norm":float(parameter_g.norm()),
                               "actual_update_norm":float(change.norm())}
                    if arm=="anchor" and first["parameter"]["max_abs"]<=1e-8:
                        raise ValueError("Exact relation did not move the whole-parameter gradient at shared initialization.")
                    probe_seconds+=time.perf_counter()-probe
                check_seconds+=probe_seconds
                step=idx+1
                record={"step":step,"base_loss":float(base.detach()),"loss":float(loss.detach()),
                        "relation_loss":float(relation.detach()),"optimizer_applied":True,
                        "step_wall_seconds":max(0,time.perf_counter()-tick-probe_seconds),
                        "whole_cpu_seconds":time.process_time()-ctick,**extra,**cost}
                history.append(record)
                log.write(json.dumps(record,allow_nan=False)+"\n")
                log.flush()
                if step%32==0 or step==len(tape):
                    checkpoint()
            else:
                state="complete"
        if not state=="complete":
            development=None
            eval_seconds=0.
        else:
            mark=time.perf_counter()
            development=workload.evaluate(model)
            eval_seconds=time.perf_counter()-mark
    except (Exception,KeyboardInterrupt) as exc:
        error=f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        state="failed"
        development=None
        eval_seconds=0.
    total=lambda k:sum(row.get(k,0) for row in history)
    receipt={**key,"status":state,"error":error,"started_at":started,"finished_at":utc(),"pid":os.getpid(),
             "completed_step":step,"steps":len(tape),"end_model_sha256":model_digest(model),"development":development,
             "checkpoint_sha256":sha256(latest) if latest.is_file() else None,"first_update":first,
             "wall_seconds_this_segment":time.perf_counter()-begin,"cpu_seconds_this_segment":time.process_time()-start_cpu,
             "step_wall_seconds":total("step_wall_seconds"),"step_cpu_seconds":total("whole_cpu_seconds"),
             "first_step_probe_seconds_this_segment":check_seconds,"evaluation_seconds":eval_seconds,
             "physical_shots":0,"modeled_shots":total("modeled_shots"),
             "gaussian_equivalent_shots":total("gaussian_equivalent_shots"),
             "student_settings":total("student_settings"),"teacher_settings":total("teacher_settings"),
             "target_hits":sum(r.get("reuse")=="target_hit" for r in history),
             "stale_hits":sum(r.get("reuse")=="teacher_and_student_stale" for r in history),
             "maximum_stale_angle_drift":max((r.get("angle_drift_l2",0) for r in history),default=0)}
    write_json(directory/f"receipt-{os.getpid()}.json",receipt)
    write_json(endpoint,receipt)
    print(json.dumps({"domain":domain,"lane":lane,"arm":arm,"seed":seed,"status":state,"step":step,"development":development},
                     allow_nan=False),flush=True)
    return receipt


def register(conf,domain,lane,seed):
    if lane=="cache":
        options=[(k,conf["cache"]["q"]) for k in ("cold_cache_tape","target_cache","both_stale")]
    else:
        options=[("anchor",None)]+[(f"{law}_{q}",q) for q in conf["q"][domain] for law in ("physical","gaussian")]
    random.Random(sampled.make_seed("SHOT002",domain,lane,seed,"arm-order")).shuffle(options)
    return [("exact",None),*options]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",required=True,choices=("mnist","wikitext"))
    parser.add_argument("--canonical",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--wall-minutes",type=float)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    conf=read_json(CONFIG)
    no_later_than=conf["registration"]["wall_minutes"]
    allocation=no_later_than if args.wall_minutes is None else args.wall_minutes
    if not 0 < allocation <= no_later_than:
        parser.error("Wall allocation must be in (0, 480] minutes.")
    psutil.Process().cpu_affinity([conf["logical_cpu"]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started,begin,cpu=utc(),time.perf_counter(),time.process_time()
    checks=check_equivalence(conf)
    if args.check_only:
        print(json.dumps(checks,allow_nan=False))
        return 0
    if args.resume and not args.output.is_dir():
        raise ValueError("Resume requested without prior run artifacts.")
    args.output.mkdir(parents=True,exist_ok=args.resume)
    code=git_info(ROOT)
    run_id={"code":code["commit"],"config_sha256":sha256(CONFIG),"protocol_sha256":sha256(PROTOCOL),"domain":args.domain,
            "sources":{name:sha256(ROOT/name) for name in ("workstreams/experiments/shot002/run.py","src/qrkd/sampled_training.py",
                                         "src/qrkd/physical_sampling.py","src/qrkd/dense.py",
                                         "scripts/run_approximation_trials.py","configs/experiments/apx002_p1.json")}}
    identity=args.output/"identity.json"
    if identity.exists() and read_json(identity)!=run_id:
        raise ValueError("Resume requires the identical recorded code and configuration.")
    write_json(identity,run_id)
    write_json(args.output/"checks.json",checks)
    results=[]
    issue=None
    status="complete"
    print(f"pid={os.getpid()} SHOT-002 domain={args.domain} output={args.output.resolve()}",flush=True)
    try:
        apx=apx_workloads()
        workload=(apx.Vision if args.domain=="mnist" else apx.Language)(args.canonical,args.output)
        write_json(args.output/"workload.json",workload.info)
        deadline=time.monotonic()+allocation*60
        lanes={"primary":conf["seeds"][args.domain]}
        if args.domain=="mnist":
            lanes["cache"]=conf["cache"]["seeds"]
        for lane,seeds in lanes.items():
            for seed in seeds:
                block=1 if lane=="primary" else conf["cache"]["updates_per_key"]
                tape,ledger=plan(workload,seed,block)
                if len(tape)!=conf["steps"][args.domain]:
                    raise ValueError("Unexpected APX tape dose.")
                write_json(args.output/f"schedule--{lane}--{seed}.json",ledger)
                reference=args.output/f"reference--{lane}--{seed}.pt"
                for arm,q in register(conf,args.domain,lane,seed):
                    receipt=trial(workload,conf,args.domain,lane,seed,arm,q,tape,ledger,args.output,reference,deadline)
                    results.append(receipt)
                    if receipt["status"]!="complete":
                        status=receipt["status"]
                        break
                if status!="complete":
                    break
            if status!="complete":
                break
    except (Exception,KeyboardInterrupt) as e:
        issue=f"{type(e).__name__}: {e}"
        traceback.print_exc()
        status="failed"
    persistent=[p for p in args.output.rglob("*") if p.is_file() and not p.name.startswith("manifest")]
    manifest={**run_id,"task_id":"SHOT-002","status":status,"exit_code":int(status=="failed"),"error":issue,
              "pid":os.getpid(),"started_at":started,"finished_at":utc(),"available_cpu":psutil.Process().cpu_affinity(),
              "wall_seconds":time.perf_counter()-begin,"cpu_seconds":time.process_time()-cpu,"source":code,
              "peak_cpu_resident":peak_process_memory(),"torch":str(torch.__version__),"numpy":np.__version__,
              "physical_shots":0,"trials":results,"argv":[sys.executable,"-s","-B","-X","utf8",*sys.argv],
              "artifact_sha256":{p.relative_to(args.output).as_posix():sha256(p) for p in sorted(persistent)}}
    write_json(args.output/f"manifest-{os.getpid()}.json",manifest)
    write_json(args.output/"manifest.json",manifest)
    return manifest["exit_code"]


if __name__=="__main__":
    raise SystemExit(main())
