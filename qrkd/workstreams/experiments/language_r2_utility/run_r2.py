"""Prepare W2-R2-D1 or execute exactly one explicitly admitted matched R2 arm."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import route

EXECUTION = "W2-R2-D1"
ARM = "exact_transfer_r2"
PLAN = "54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
MINI_SOURCE = {
    "run_minilm.py":"9ba5dd9f12d2f22e92c5a1d150334caf3c26061400a4121d3ad80f68998e173d",
    "adapter.py":"0be99176a41061659512e4884c469fdf9cabfaff0b47e4514eb6fc5d1005097c",
}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def miniature_dependencies(path):
    for name,value in MINI_SOURCE.items():
        need(sha(path/name)==value,f"Frozen MiniLM receipt dependency differs: {name}")
    sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location("frozen_r2_mini_dependency",path/"run_minilm.py")
    mini=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mini)
    need(Path(mini.adapter.__file__).resolve()==(path/"adapter.py").resolve(),"Wrong immutable MiniLM adapter import.")
    return mini


def diversity(states):
    need(len(states)==3 and len({x["state_sha256"] for x in states})==3 and
         all(len(x["state_sha256"])==64 and all(c in "0123456789abcdef" for c in x["state_sha256"]) for x in states),
         "Exactly three distinct historical CPU state digests are required.")
    for row in states:
        need(all(type(row[k]) in (int,float) and math.isfinite(row[k]) for k in
                 ("r1_grad_l2","r2_grad_l2","cosine")) and row["r1_grad_l2"]>0 and row["r2_grad_l2"]>0 and
                 -1<=row["cosine"]<=1,"A historical state is stationary, nonfinite, or outside the cosine domain.")
    return statistics.median(r["cosine"] for r in states)


def gate_for(args, util, helper):
    gate_sha=sha(args.gate)
    gate=read(args.gate)
    need(gate_sha==args.gate_sha256 and gate["schema"]=="W2-R2-D1-gate-v1" and gate["status"]=="authorized" and
         gate["execution_id"]==EXECUTION and gate["registered_utility_plan_sha256"]==PLAN and
         gate["registered_r2_reference"]=="de70cf1:src/qrkd/analytic.py" and
         gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT and
         gate["paid_compute"] is False and gate["protected_lanes"] is False,"A separate positive W2-R2-D1 grant is required.")
    source=gate["source_sha256"]
    need(source["run_r2.py"]==sha(__file__) and source["route.py"]==sha(Path(__file__).with_name("route.py")),
         "Actual R2 runner source differs from the approved bytes.")
    owner=gate["owner"]
    env=os.environ.get("CODEX_THREAD_ID")
    need(owner["native_thread_id"]==args.owner_id and (not env or env==args.owner_id) and
         owner["machine_node_sha256"]==util.machine_fingerprint() and gate["logical_cpu"]==args.cpu_core and
         gate["approved_output_path_sha256"]==util.output_fingerprint(args.output) and args.output.name==EXECUTION and
         gate["owner_custody_ref"] and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU",
         "Actual remote owner, GPU, CPU core, or output path differs.")
    review=gate["independent_transfer_review"]
    need(review["decision"]=="accepted_exact_r2_transfer" and review["reviewer"] and review["commit"] and
         sha(args.independent_review)==review["artifact_file_sha256"],"An independent exact-transfer review artifact is required.")
    decision=gate["fit_only_diversity"]
    need(decision["scope"]=="three_prespecified_historical_cpu_states_fit_only" and decision["producer"] and
         review["reviewer"]!=decision["producer"] and sha(args.diversity_receipt)==decision["artifact_file_sha256"],
         "A separate prespecified fit-only diversity artifact and reviewer are required.")
    median=diversity(decision["states"])
    need(decision["median_cosine"]==median and median<=.95,
         f"R2 diversity gate fails: median cosine {median} exceeds the registered .95 ceiling.")
    limits=gate["limits"]
    numeric=("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","reserve_drain_s")
    need(limits["max_utility_updates"]==127 and limits["max_evaluation_targets"]==118080 and gate["max_calibration_anchors"]==4 and
         all(type(limits[k]) in (int,float) and math.isfinite(limits[k]) and limits[k]>=0 for k in numeric) and
         30<=limits["reserve_drain_s"]<=120 and limits["reserve_drain_s"]<limits["max_utility_wall_s"]<=900 and
         limits["initial_pilot_prior_gpu_s"]+limits["max_utility_wall_s"]<=3600 and
         limits["campaign_prior_gpu_s"]+limits["max_utility_wall_s"]<=14400 and
         limits["initial_pilot_prior_gpu_s"]<=limits["campaign_prior_gpu_s"],"Invalid cumulative R2 grant.")
    return gate,gate_sha


def verify_closed_minilm(path, gate, util):
    prior=gate["prior_minilm"]
    ident=read(path/"identity.json")
    journal=util.records(path/"budget.jsonl")
    owner=gate["owner"]
    need(sha(path/"identity.json")==prior["identity_file_sha256"] and
         sha(path/"gate.json")==prior["approved_gate_sha256"]==ident["gate_sha256"] and
         sha(path/"budget.jsonl")==prior["budget_file_sha256"] and
         ident["prior_utility_plan_sha256"]==PLAN and ident["teacher_tensor_sha256"]==util.EXPECTED_TEACHER_CUDA and
         ident["student_initialization_sha256"]==util.EXPECTED_INIT and ident["fit_tape_sha256"]==TAPE and
         ident["development_ownership_sha256"]==OWNERS and
         all(ident["device"][k]==owner["gpu"][k] for k in ("name","driver_version","memory.total","fingerprint_sha256")),
         "Prior MiniLM pinned identities or remote adapter differ.")
    fit=util.records(path/"causal_minilm"/"optimizer-steps.jsonl")
    need(journal and journal[-1]["event"]=="exit" and journal[-1]["status"]=="complete" and
         journal[-1]["attempted_updates"]==127 and journal[-1]["evaluation_target_reserve"]==118080 and
         len(fit)==127 and [x["step"] for x in fit]==list(range(1,128)) and fit[-1]["owned_so_far"]==32976 and
         all(x["values"]["optimizer_applied"] is True for x in fit) and
         (path/"causal_minilm"/"complete.json").exists() and
         (path/"causal_minilm"/"endpoint-0127.json").exists(),"The prior MiniLM fit or its official terminal is incomplete.")
    return {**prior,"charged_native_wall_s":journal[-1]["total_charged_s"],
            "prior_runtime_numeric_fields":ident["runtime"],"read_prior_quality_scores":False}


def setup(args,util,helper,gpu):
    base,analytic,_,dense,_,native=helper.load_native(args.base_root)
    runtime=helper.bind(args,base,gpu)
    args.device="cuda" if gpu else "cpu"
    plan,bundle=util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
        args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"weight",4.0)
    need(util.digest(plan)==PLAN and plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"]==TAPE and
         plan["development"]["ownership_sha256"]==OWNERS,"Materialized plan, fit tape, or dev ledger changed.")
    return base,native,analytic,dense,runtime,plan,bundle


def calibration(args,util,helper,mini,base,native,analytic,dense,plan,bundle,guard):
    output=args.output/"calibration.json"
    starter=args.output/"calibration.started.json"
    if output.exists():
        existing=read(output)
        need(existing["compiled_plan_sha256"]==PLAN and existing["native_backend"]==analytic.BACKEND and
             existing["initialization_sha256"]==util.EXPECTED_INIT and len(existing["anchors"])==4 and
             existing["optimizer_updates"]==existing["development_scores"]==0,
             "Previously sealed fit-only R2 calibration differs.")
        return existing
    need(not starter.exists(),"An unclosed calibration already spent the same four-anchor grant.")
    helper.write_json(starter,{"started_utc":util.utc(),"anchors_limit":4,"compiled_plan_sha256":PLAN})
    result=route.calibrate(base,native,analytic,dense,util,mini.adapter,plan,bundle,guard,
                           lambda row:util.append(args.output/"calibration-anchors.jsonl",row))
    result.update(compiled_plan_sha256=PLAN,native_backend=analytic.BACKEND)
    helper.write_json(output,result)
    return result


def gpu_run(args,util,helper,mini,gate,gate_sha):
    start=time.monotonic()
    path=args.output
    passport=path/"gate.json"
    if passport.exists():
        need(sha(passport)==gate_sha,"A different R2 run owns the durable directory.")
    else:
        with passport.open("xb") as handle:
            handle.write(args.gate.read_bytes())
    budget=None
    result={"status":"failed"}
    try:
        budget=util.Budget(path/"budget.jsonl",gate_sha,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        prior=mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        minilm=verify_closed_minilm(args.prior_minilm_dir,gate,util)
        used=prior["charged_native_wall_s"]+minilm["charged_native_wall_s"]
        need(gate["limits"]["initial_pilot_prior_gpu_s"]>=used,"The approved accounting omits prior completed fits.")
        verified=helper.verify_inputs(args)
        gpu=util.verify_physical_gpu(args,helper,gate)
        base,native,analytic,dense,runtime,plan,bundle=setup(args,util,helper,gpu)
        teacher=bundle[2]
        software=prior["prior_runtime_numeric_fields"]
        need(base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA and
             all(runtime[k]==value==minilm["prior_runtime_numeric_fields"][k] for k,value in software.items()),
             "New and historical teacher/software/precision identities differ.")
        budget.guard()
        cal=calibration(args,util,helper,mini,base,native,analytic,dense,plan,bundle,budget.guard)
        physical=runtime.pop("gpu")["selected"]
        hardware={k:physical[k] for k in ("name","driver_version","memory.total","compute_cap")}
        hardware["fingerprint_sha256"]=util.gpu_fingerprint(physical)
        runtime.pop("pid",None)
        identity={"gate_sha256":gate_sha,"native_commit":helper.BASE,"input_release":helper.INPUT,
                  "teacher_tensor_sha256":util.EXPECTED_TEACHER_CUDA,"initialization_sha256":util.EXPECTED_INIT,
                  "fit_tape_sha256":TAPE,"dev_ownership_sha256":OWNERS,"coefficient":cal["coefficient"],
                  "calibration_sha256":sha(path/"calibration.json"),"hardware":hardware,"runtime":runtime,
                  "prior_utility_meta":prior,"prior_minilm_meta":minilm}
        if (path/"identity.json").exists():
            need(read(path/"identity.json")==identity,"Resumed R2 source/scale, runtime or prior identity differs.")
        else:
            helper.write_json(path/"identity.json",identity)
            helper.write_json(path/"provenance.json",{"bound_inputs":verified,"argv":[sys.executable,*sys.argv]})
        trial=replace(bundle[-1]["ordinary_kd"],family=route.FAMILY,relation_coefficient=cal["coefficient"])
        fit=util.fit_arm(args,helper,base,route.proxy(base,native,analytic),budget,plan,
                        (*bundle[:-1],{ARM:trial}),ARM,util.digest(identity))
        trace=util.records(path/ARM/"optimizer-steps.jsonl")
        need(len(trace)==127 and fit["applied_updates"]==budget.attempts==127 and
             fit["owned_training_targets"]==32976 and fit["endpoints"][0]["owned_targets"]==budget.eval_attempted==118080 and
             base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA,"Wrong fitted/owned dose or changed teacher.")
        times=[r["values"]["synchronized_complete_step_wall_s"] for r in trace]
        result={"status":"complete","arm":fit,"coefficient":cal["coefficient"],
                "calibration_anchors":4,"calibration_optimizer_updates":0,"historical_refits":0,
                "synchronized_fit_wall_s_sum":math.fsum(times),"synchronized_fit_wall_s_median":statistics.median(times),
                "max_gpu_training_memory_bytes":{k:max(r["values"]["gpu_memory"]["peak_bytes"][k] for r in trace)
                                                 for k in ("allocated","reserved")}}
    except util.Paused as error:
        result={"status":"paused","reason":str(error)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"])
        result.update(execution_id=EXECUTION,gate_sha256=gate_sha,whole_invocation_wall_s=time.monotonic()-start,
                      finished_utc=util.utc(),pid=os.getpid())
        helper.write_json(path/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(path)}),flush=True)
    return int(result["status"]=="failed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("cpu-dry","gpu"),required=True)
    for field in ("base-root","input-root","utility-root","efficiency-runner","minilm-root","validation-projection","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    for field in ("prior-utility-dir","prior-minilm-dir","gate","stop-file","independent-review","diversity-receipt"):
        parser.add_argument("--"+field,type=Path)
    parser.add_argument("--gate-sha256")
    parser.add_argument("--owner-id")
    parser.add_argument("--cpu-core",type=int,default=4)
    parser.add_argument("--device-policy",choices=("rtx4070-laptop",),default="rtx4070-laptop")
    parser.add_argument("--segment-minutes",type=float,default=15)
    args=parser.parse_args()
    for field,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,field,value.resolve())
    mini=miniature_dependencies(args.minilm_root)
    util=mini.utility_helpers(args.utility_root)
    helper=util.load_efficiency(args.efficiency_runner)
    release=(args.prior_utility_dir,args.prior_minilm_dir,args.gate,args.gate_sha256,args.owner_id,
             args.stop_file,args.independent_review,args.diversity_receipt)
    if args.mode=="gpu":
        if not all(release) or not 0<args.segment_minutes<=15:
            parser.error("GPU requires positive evidence-bound admission, both closed controls, and a <=15 minute allocation.")
        gate,gate_sha=gate_for(args,util,helper)
        args.output.mkdir(parents=True,exist_ok=True)
        with ExitStack() as stack:
            stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
            stack.enter_context(util.lock(args.output/".r2-writer.lock"))
            latest=args.output/"latest-run-status.json"
            if latest.exists() and read(latest)["status"]=="complete":
                need(read(latest)["gate_sha256"]==gate_sha,"Terminal output has a different grant.")
                print("This single R2 fit already completed.")
                return 0
            return gpu_run(args,util,helper,mini,gate,gate_sha)
    if any(release):
        parser.error("The local CPU rehearsal uses no prior scores, owner receipt, or positive launch grant.")
    args.output.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic()
    code=1
    try:
        verified=helper.verify_inputs(args)
        base,native,analytic,dense,runtime,plan,bundle=setup(args,util,helper,None)
        cal=calibration(args,util,helper,mini,base,native,analytic,dense,plan,bundle,lambda:None)
        result={"status":"complete","provenance":verified,"runtime":runtime,"coefficient":cal["coefficient"],
                "calibration_file_sha256":sha(args.output/"calibration.json"),"argv":[sys.executable,*sys.argv]}
        code=0
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    result.update(whole_invocation_wall_s=time.monotonic()-begin,optimizer_updates=0,development_scores=0,exit_code=code)
    helper.write_json(args.output/"cpu-dry.json",result)
    print(json.dumps({"status":result["status"],"receipt_sha256":sha(args.output/"cpu-dry.json")}))
    return code


if __name__=="__main__":
    raise SystemExit(main())
