"""Calibrate and execute one score-blind MiniLM-style W2 arm on the utility tape."""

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

import adapter

EXECUTION = "W2-MINILM1"
REGISTRATION = "b68f32b3fe547e1a32739555ca4b81fe6b689660"
OBJECTIVE = "fabb2b25ba4adbb5cd47cecfa1f73def6ab08c2fffc8df8d2d1024abf5019286"
PLAN = "54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
ARM = "causal_minilm"
BASE_SOURCE = {
    "run.py":"1bcb9a047b390c55e998bb0c485e9378231438809c9660cbd891947ff083aded",
    "budget.py":"d0b589c8c89557a0a1312e73429d4c6e8d18563a23d747ac8a5472dddaf0c373",
    "prepare_dev.py":"46bc2a54f09299c8e202138d09110458f8e197c09dab5f669134c44af014ef3c",
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    apart=importlib.util.module_from_spec(spec)
    sys.modules[name]=apart
    spec.loader.exec_module(apart)
    return apart


def utility_helpers(folder):
    for filename, expected in BASE_SOURCE.items():
        need(sha(folder/filename)==expected,f"Frozen utility dependency changed: {filename}")
    sys.path.insert(0,str(folder))
    return module(folder/"run.py","frozen_minilm_utility_dependency")


def verify_prior(root, grant, util, helper):
    """Read training and custody identities only. The prior development scores stay closed."""
    gate=grant["prior_utility"]
    identity=read(root/"identity.json")
    utility_gate=read(root/"gate.json")
    native_runtime=read(root/"provenance.json")["runtime"]
    plan=read(root/"compiled-plan.json")
    need(sha(root/"identity.json")==gate["identity_file_sha256"] and
         sha(root/"gate.json")==gate["approved_gate_sha256"]==identity["gate_sha256"] and
         identity["compiled_plan_sha256"]==util.digest(plan)==PLAN and
         identity["model_teacher_sha256"]==util.EXPECTED_TEACHER_CUDA and
         identity["precision"]=="FP16 native AMP with GradScaler, TF32 disabled" and
         identity["native_commit"]==helper.BASE and identity["logical_cpu"]==grant["logical_cpu"],
         "The prior three utility arms used a different source, model, CPU, plan, or numeric identity.")
    owner=grant["owner"]
    need(all(identity["device"][key]==owner["gpu"][key] for key in ("name","driver_version","memory.total","fingerprint_sha256")) and
         utility_gate["owner"]["native_thread_id"]==owner["native_thread_id"],
         "The prior utility control set used a different remote adapter/owner.")
    journal=util.records(root/"budget.jsonl")
    need(journal and journal[-1]["event"]=="exit" and journal[-1]["status"]=="complete" and
         journal[-1]["attempted_updates"]==381 and journal[-1]["evaluation_target_reserve"]==354240,
         "The prior utility panel is incomplete.")
    for arm in plan["arm_order"]:
        fits=util.records(root/arm/"optimizer-steps.jsonl")
        need(len(fits)==127 and [r["step"] for r in fits]==list(range(1,128)) and
             fits[-1]["owned_so_far"]==32976 and all(r["values"]["optimizer_applied"] is True for r in fits) and
             (root/arm/"complete.json").is_file() and (root/arm/"endpoint-0127.json").is_file(),
             "A prior utility arm lacks the exact applied dose or terminal receipts.")
    compatible={k:native_runtime[k] for k in ("torch","torch_cuda_build","transformers","tokenizers",
                "tf32_matmul","tf32_cudnn","deterministic_algorithms","logical_cpu","matmul_precision")}
    return {"prior_gate_sha256":gate["approved_gate_sha256"],"prior_identity_file_sha256":gate["identity_file_sha256"],
            "budget_file_sha256":sha(root/"budget.jsonl"),"charged_native_wall_s":journal[-1]["total_charged_s"],
            "prior_runtime_numeric_fields":compatible,
            "read_prior_quality_scores":False,"verified_full_utility_arms":list(plan["arm_order"])}


def verify_gate(args,util,helper):
    gate=read(args.gate)
    raw_hash=sha(args.gate)
    need(raw_hash==args.gate_sha256 and gate["schema"]=="W2-MINILM1-gate-v1" and
         gate["status"]=="authorized" and gate["execution_id"]==EXECUTION and
         gate["registered_utility_plan_sha256"]==PLAN and gate["native_commit"]==helper.BASE
         and gate["input_release"]==helper.INPUT and gate["registration_commit"]==REGISTRATION and
         gate["paid_compute"] is False and gate["protected_lanes"] is False,
         "A separate positively approved MiniLM grant is required.")
    source=gate["source_sha256"]
    actual={"run_minilm.py":sha(__file__),"adapter.py":sha(Path(__file__).with_name("adapter.py")),
            "objective.py":sha(args.objective)}
    need(all(source.get(k)==value for k,value in actual.items()),"Approved MiniLM source bytes differ.")
    owner=gate["owner"]
    environment=os.environ.get("CODEX_THREAD_ID")
    need(owner["native_thread_id"]==args.owner_id and (not environment or environment==args.owner_id) and
         owner["machine_node_sha256"]==util.machine_fingerprint() and
         gate["approved_output_path_sha256"]==util.output_fingerprint(args.output) and
         args.output.name==EXECUTION and gate["owner_custody_ref"] and args.cpu_core==gate["logical_cpu"],
         "Remote operator, adapter host, CPU binding or output directory differs.")
    lim=gate["limits"]
    need(lim["max_utility_updates"]==127 and lim["max_evaluation_targets"]==118080 and
         gate["max_calibration_anchors"]==4 and
         all(type(lim[k]) in (int,float) and math.isfinite(lim[k]) and lim[k]>=0 for k in
             ("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","reserve_drain_s")) and
         30<=lim["reserve_drain_s"]<=120 and lim["reserve_drain_s"]<lim["max_utility_wall_s"]<=1800 and
         lim["initial_pilot_prior_gpu_s"]+lim["max_utility_wall_s"]<=3600 and
         lim["campaign_prior_gpu_s"]+lim["max_utility_wall_s"]<=14400 and
         lim["initial_pilot_prior_gpu_s"]<=lim["campaign_prior_gpu_s"],"Invalid cumulative MiniLM authorization limits.")
    return gate,raw_hash


def prepare(args,util,helper,objective,gpu):
    base,_,_,_,_,native=helper.load_native(args.base_root)
    runtime=helper.bind(args,base,gpu)
    args.device="cuda" if gpu else "cpu"
    plan,bundle=util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
        args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"weight",4.0)
    need(util.digest(plan)==PLAN and plan["development"]["owned_targets"]==118080 and
         plan["workload"]["paired_endpoints"]["127"]["owned_train_targets"]==32976,
         "Materialized run changes the locked paired plan.")
    need(objective.causal_qkv_relation and objective.joint_gradient_calibration and objective.window_anchors_and_pairs,
         "The independent MiniLM objective API is incomplete.")
    return base,native,runtime,plan,bundle


def calibration(args,util,helper,base,native,objective,plan,bundle,guard):
    file=args.output/"calibration.json"
    starter=args.output/"calibration.started.json"
    if file.exists():
        saved=read(file)
        need(saved["prior_plan_sha256"]==PLAN and saved["objective_sha256"]==sha(args.objective) and
             saved["init_sha256"]==util.EXPECTED_INIT and len(saved["anchors"])==4 and
             saved["optimizer_updates"]==saved["development_scored"]==0,
             "Saved MiniLM coefficient or its fit-only provenance changed.")
        return saved
    need(not starter.exists(),"An unclosed calibration consumed its recorded anchor authorization.")
    helper.write_json(starter,{"started_utc":util.utc(),"prior_plan_sha256":PLAN,"cap":4})
    def receipt(row):
        util.append(args.output/"calibration-anchors.jsonl",row)
    completed=adapter.calibrate(base,native,objective,util,plan,bundle,guard,receipt)
    completed.update(prior_plan_sha256=PLAN,objective_sha256=sha(args.objective))
    helper.write_json(file,completed)
    return completed


def minilm_fit(args,util,helper,base,native,objective,plan,bundle,coef,budget,identity):
    trial=bundle[-1]["ordinary_kd"]
    minis={ARM:replace(trial,family="causal_minilmv2_style",relation_coefficient=coef)}
    trained=util.fit_arm(args,helper,base,adapter.proxy(base,native,objective),budget,
                        plan,(*bundle[:-1],minis),ARM,util.digest(identity))
    elapsed=util.records(args.output/ARM/"optimizer-steps.jsonl")
    need(len(elapsed)==127 and trained["applied_updates"]==127 and trained["owned_training_targets"]==32976 and
         trained["endpoints"][0]["owned_targets"]==118080, "The MiniLM terminal dose differs.")
    times=[r["values"]["synchronized_complete_step_wall_s"] for r in elapsed]
    peak={k:max(r["values"]["gpu_memory"]["peak_bytes"][k] for r in elapsed) for k in ("allocated","reserved")}
    return {"arm":trained,"synchronized_optimizer_wall_s_sum":math.fsum(times),
            "synchronized_optimizer_wall_s_median":statistics.median(times),"max_gpu_training_memory_bytes":peak}


def gpu_run(args,util,helper,objective,gate,gate_sha):
    start=time.monotonic()
    path=args.output
    passport=path/"gate.json"
    if passport.exists():
        need(sha(passport)==gate_sha,"Previously authorized execution directory differs.")
    else:
        with passport.open("xb") as handle:
            handle.write(args.gate.read_bytes())
    budget=None
    result={"status":"failed"}
    try:
        budget=util.Budget(path/"budget.jsonl",gate_sha,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        prior=verify_prior(args.prior_utility_dir,gate,util,helper)
        need(gate["limits"]["initial_pilot_prior_gpu_s"]>=prior["charged_native_wall_s"],
             "Initial pilot accounting omits prior utility wall.")
        verified=helper.verify_inputs(args)
        gpu=util.verify_physical_gpu(args,helper,gate)
        base,native,runtime,plan,bundle=prepare(args,util,helper,objective,gpu)
        teacher=bundle[2]
        need(base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA and runtime["logical_cpu"]==gate["logical_cpu"] and
             all(runtime[k]==value for k,value in prior["prior_runtime_numeric_fields"].items()),
             "The new arm's actual frozen teacher, software or deterministic precision differs.")
        budget.guard()
        cal=calibration(args,util,helper,base,native,objective,plan,bundle,budget.guard)
        device=runtime.pop("gpu")
        hardware={k:device["selected"][k] for k in ("name","driver_version","memory.total","compute_cap")}
        hardware["fingerprint_sha256"]=util.gpu_fingerprint(device["selected"])
        identity={"gate_sha256":gate_sha,"prior_utility_plan_sha256":PLAN,"teacher_tensor_sha256":util.EXPECTED_TEACHER_CUDA,
                  "student_initialization_sha256":util.EXPECTED_INIT,"fit_tape_sha256":plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"],
                  "development_ownership_sha256":plan["development"]["ownership_sha256"],"device":hardware,
                  "runtime":runtime,"raw_objective_sha256":sha(args.objective),
                  "calibration_file_sha256":sha(path/"calibration.json"),"coefficient":cal["coefficient"],
                  "historical_control_identity":prior}
        ident=path/"identity.json"
        if ident.exists():
            previous=read(ident)
            # PID changes across administrative segments, the effective runtime does not.
            previous["runtime"].pop("pid",None)
            identity["runtime"].pop("pid",None)
            need(previous==identity,"MiniLM resume runtime, dose, coefficient, or custody changed.")
        else:
            identity["runtime"].pop("pid",None)
            helper.write_json(ident,identity)
            helper.write_json(path/"provenance.json",{"model_input_contract":verified,"argv":[sys.executable,*sys.argv]})
        fit=minilm_fit(args,util,helper,base,native,objective,plan,bundle,cal["coefficient"],budget,identity)
        need(base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA and budget.attempts==127 and budget.eval_attempted==118080,
             "Final one-arm budget, dev ownership, or teacher identity differs.")
        result={"status":"complete","scope":"one new matched arm; no historical control refits",
                "coefficient":cal["coefficient"],"calibration_optimizer_updates":0,"calibration_anchors":4,
                "prior_utility":{"identity":prior,"used_scores_for_design_or_training":False},**fit}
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
    for field in ("base-root","input-root","utility-root","efficiency-runner","validation-projection","objective","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    for field in ("prior-utility-dir","gate","stop-file"):
        parser.add_argument("--"+field,type=Path)
    parser.add_argument("--gate-sha256")
    parser.add_argument("--owner-id")
    parser.add_argument("--cpu-core",type=int,default=4)
    parser.add_argument("--device-policy",choices=("auto-eligible","rtx4080","rtx4070-laptop"),default="auto-eligible")
    parser.add_argument("--segment-minutes",type=float,default=30)
    args=parser.parse_args()
    for field,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,field,value.resolve())
    need(sha(args.objective)==OBJECTIVE,"The prospectively bound MiniLM objective bytes differ.")
    util=utility_helpers(args.utility_root)
    helper=util.load_efficiency(args.efficiency_runner)
    if args.mode=="gpu":
        if not all((args.prior_utility_dir,args.gate,args.stop_file,args.gate_sha256,args.owner_id)) or not 0<args.segment_minutes<=30:
            parser.error("GPU requires a separate custody grant and existing compatible utility receipts.")
        gate,gate_sha=verify_gate(args,util,helper)
        objective=module(args.objective,"bound_causal_minilm_objective")
        args.output.mkdir(parents=True,exist_ok=True)
        with ExitStack() as stack:
            stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
            stack.enter_context(util.lock(args.output/".minilm-writer.lock"))
            latest=args.output/"latest-run-status.json"
            if latest.exists() and read(latest)["status"]=="complete":
                need(read(latest)["gate_sha256"]==gate_sha,"Completed output was authorized separately.")
                print("This one-arm grant already completed.")
                return 0
            return gpu_run(args,util,helper,objective,gate,gate_sha)
    if any((args.gate,args.gate_sha256,args.owner_id,args.prior_utility_dir,args.stop_file)):
        parser.error("CPU smoke is a separate fit-only verification.")
    args.output.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic()
    try:
        provenance=helper.verify_inputs(args)
        objective=module(args.objective,"bound_causal_minilm_objective")
        base,native,runtime,plan,bundle=prepare(args,util,helper,objective,None)
        cal=calibration(args,util,helper,base,native,objective,plan,bundle,lambda:None)
        result={"status":"complete","optimizer_updates":0,"development_scores":0,"runtime":runtime,"source":provenance,
                "argv":[sys.executable,*sys.argv],"coefficient":cal["coefficient"],"four_anchor_calibration_file_sha256":sha(args.output/"calibration.json")}
        code=0
    except Exception:
        result={"status":"failed","error":traceback.format_exc(),"optimizer_updates":0,"development_scores":0}
        code=1
    result["whole_invocation_wall_s"]=time.monotonic()-begin
    helper.write_json(args.output/"cpu-dry.json",result)
    print(json.dumps({"status":result["status"],"receipt_sha256":sha(args.output/"cpu-dry.json")}))
    return code


if __name__=="__main__":
    raise SystemExit(main())
