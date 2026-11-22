"""Execute the single separately authorized all-window native R1 coverage pilot."""

import argparse
from contextlib import ExitStack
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

import check_fit
import pair_support

EXECUTION="W2-COVER-R1"
ARM="covered_trig_r1"
PLAN="54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
RECIPE="lambda4-occurrence-weighted-native-R1-all-physical-B1"
PROTOCOL_SHA="35535867bd7d32affb7e24a5b3ac583ebb8cd12eac18f5908b87f45209b3c563"
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
ALL_EDGE_DIGEST="e5f115bfaaaef3ff2c19e6e3b2677aeb27b4b9a9fa358859c10bec7987b3a36b"
ORIGINAL_MINILM_GATE_SHA="133ae3e7481c6ed9279aa7e044b8dd1de9dbb690806759383426a73f93268add"
R2_DEPS={"run_r2.py":"dc13a94588ff7bb4bf5462ed7c62911206d1059fe8fde5aa1d1afcacfd7c0366",
         "route.py":"62f685982a5c11cb070b9e4a7a9a7b802b8d77df16082f21f14471c344efc0ae"}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def dependencies(args):
    folder=args.receipt_helpers
    for filename,frozen in R2_DEPS.items():
        need(sha(folder/filename)==frozen,f"Immutable receipt helper changed: {filename}")
    sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location("coverage_receipt_helpers",folder/"run_r2.py")
    previous=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    need(Path(previous.route.__file__).resolve()==(folder/"route.py").resolve(),"Wrong pinned receipt helper route.")
    mini=previous.miniature_dependencies(args.minilm_root)
    util=mini.utility_helpers(args.utility_root)
    return previous,mini,util,util.load_efficiency(args.efficiency_runner)


def gate_for(args, util, helper):
    gate_sha=sha(args.gate)
    gate=read(args.gate)
    need(gate_sha==args.gate_sha256 and gate["schema"]=="W2-COVER-R1-gate-v1" and
         gate["status"]=="authorized" and gate["execution_id"]==EXECUTION and gate["method"]==RECIPE and
         gate["registration_file_sha256"]==sha(args.protocol)==PROTOCOL_SHA and gate["registered_utility_plan_sha256"]==PLAN and
         gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT and
         gate["paid_compute"] is False and gate["protected_lanes"] is False,
         "Separate approved W2-COVER-R1 scientific and custody grant required.")
    source=gate["source_sha256"]
    here=Path(__file__).resolve().parent
    need(all(source[name]==sha(here/name) for name in ("run_cover.py","pair_support.py","check_fit.py")),
         "Approved W2-COVER-R1 runner bytes differ.")
    signed=gate["independent_coverage_review"]
    need(signed["decision"]=="accepted_value_gradient_and_support" and signed["reviewer"] and signed["commit"] and
         sha(args.independent_review)==signed["file_sha256"],"The signed independent window/gradient review is absent.")
    needed=gate["cpu_fit_only_proof"]
    proof=read(args.cpu_receipt)
    need(sha(args.cpu_receipt)==needed["file_sha256"] and proof["status"]=="complete" and
         proof["source_sha256"]==source and proof["optimizer_updates"]==proof["development_scores"]==0 and
         proof["development_loaded"] is False,"Exact score-blind source fit-only proof is absent.")
    owner=gate["owner"]
    env=os.environ.get("CODEX_THREAD_ID")
    need(args.owner_id==owner["native_thread_id"] and (not env or env==args.owner_id) and
         owner["machine_node_sha256"]==util.machine_fingerprint() and
         gate["approved_output_path_sha256"]==util.output_fingerprint(args.output) and
         gate["logical_cpu"]==args.cpu_core and args.output.name==EXECUTION and
         gate["owner_custody_ref"] and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU",
         "Remote owner, hardware, CPU or approved path differs.")
    lim=gate["limits"]
    bound=("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","reserve_drain_s")
    need(lim["max_utility_updates"]==127 and lim["max_evaluation_targets"]==118080 and
         all(type(lim[k]) in (int,float) and math.isfinite(lim[k]) and lim[k]>=0 for k in bound) and
         30<=lim["reserve_drain_s"]<=120 and lim["reserve_drain_s"]<lim["max_utility_wall_s"]<=900 and
         lim["initial_pilot_prior_gpu_s"]+lim["max_utility_wall_s"]<=3600 and
         lim["campaign_prior_gpu_s"]+lim["max_utility_wall_s"]<=14400 and
         lim["initial_pilot_prior_gpu_s"]<=lim["campaign_prior_gpu_s"],
         "Invalid cumulative coverage fit/evaluation/wall allocation.")
    return gate,gate_sha


def verify_minilm_control(args,util,gate,previous):
    entry=gate["prior_minilm"]
    if entry.get("kind")!="trace_validated_checkpoint_recovery":
        return previous.verify_closed_minilm(args.prior_minilm_dir,gate,util)
    path=args.prior_minilm_dir
    files=entry["native_files_sha256"]
    keys=("identity.json","gate.json","budget.jsonl","causal_minilm/optimizer-steps.jsonl")
    need(all(sha(path/name)==files[name] for name in keys) and entry["independent_terminal_review_ref"],
         "The independently signed recovered MiniLM return no longer matches its CPU-safe metadata.")
    identity=read(path/"identity.json")
    recovery_gate=read(path/"gate.json")
    journal=util.records(path/"budget.jsonl")
    steps=util.records(path/"causal_minilm"/"optimizer-steps.jsonl")
    need(identity["execution_id"]=="W2-MINILM1-RECOVERY-R1" and identity["gate_sha256"]==files["gate.json"] and
         identity["original_gate_sha256"]==ORIGINAL_MINILM_GATE_SHA and identity["compiled_plan_sha256"]==PLAN and
         identity["fit_tape_sha256"]==TAPE and identity["development_ownership_sha256"]==OWNERS and
         recovery_gate["owner"]==gate["owner"] and
         all(identity["device"][k]==gate["owner"]["gpu"][k] for k in ("name","driver_version","memory.total","fingerprint_sha256")),
         "The recovered control differs in actor, device, source tape, or signed evaluator.")
    need(journal and journal[-1]["event"]=="exit" and journal[-1]["status"]=="complete" and
         journal[-1]["evaluation_target_reserve"]==118080 and len(steps)==127 and
         [r["step"] for r in steps]==list(range(1,128)) and steps[-1]["owned_so_far"]==32976 and
         all(r["values"]["optimizer_applied"] is True for r in steps) and
         (path/"causal_minilm"/"complete.json").is_file(),"Recovered MiniLM control was not scientifically complete.")
    need(0<journal[-1]["total_charged_s"]<=entry["actual_recovery_outer_wall_s"]<=600 and
         entry["original_outer_wall_s"]==31.34299999999348,
         "The prior recovery supervisor charge is missing or incompatible.")
    return {"prior_runtime_numeric_fields":identity["runtime"],
            "charged_native_wall_s":entry["actual_recovery_outer_wall_s"]+entry["original_outer_wall_s"],
            "independent_terminal_review_ref":entry["independent_terminal_review_ref"],
            "complete_scientific_updates":127,"original_native_amp_lifecycle":"signed trace-validated recovery",
            "source_file_sha256":files,"read_prior_quality_scores":False}


def summarize_training(args,util,bundle,base,fit):
    trace=util.records(args.output/ARM/"optimizer-steps.jsonl")
    histories=util.records(args.prior_utility_dir/"candidate_trig_r1"/"optimizer-steps.jsonl")
    need(len(trace)==len(histories)==127 and fit["applied_updates"]==127 and
         fit["owned_training_targets"]==32976 and fit["endpoints"][0]["owned_targets"]==118080,
         "Unexpected native coverage terminal dose.")
    occurrence_counts=[]
    row_digests=[]
    for index,(row,sparse,batch) in enumerate(zip(trace,histories,bundle[5],strict=True),1):
        values=row["values"]
        rows=values["relation"]["rows"]
        count=sum(x["occurrence_count"] for x in rows)
        need(row["step"]==sparse["step"]==index and row["owned_so_far"]==sparse["owned_so_far"]
             and values["valid_targets"]==sparse["values"]["valid_targets"] and values["optimizer_applied"] is True and
             len(rows)==4 and [x["owned_targets"] for x in rows]==[w.owned for w in batch] and
             count==values["relation"]["total_occurrences"] and
             [(x["document_id"],x["window_epoch"],x["window_start"],x["window_end"],x["first_owned"]) for x in rows]==
             [(w.document_id,w.epoch,w.start,w.end,w.first_target) for w in batch],
             "Mismatched paired tally or row support record.")
        occurrence_counts.append(count)
        row_digests.append([base.digest({"keys":r["keys"],"pairs":r["pairs"],
                              "triples":[(i,j,k) for i,j,k in ((0,1,2),(1,2,3)) if k<len(r["keys"])]})
                              for r in rows])
    actual_plan=base.digest(row_digests)
    need(sum(occurrence_counts)==2030 and actual_plan==ALL_EDGE_DIGEST,
         "Actual all-row relation identities differ from the registered 2,030-occurrence tape.")
    now=[row["wall_s"] for row in trace]
    old=[row["wall_s"] for row in histories]
    return {"paired_fit_update_wall_s_sum":math.fsum(now),
            "sparse_lambda4_matched_fit_update_wall_s_sum":math.fsum(old),
            "paired_median_extra_native_update_wall_s":statistics.median([a-b for a,b in zip(now,old,strict=True)]),
            "timing_comparison_scope":"same device, exact paired step index; arms executed in separate windows",
            "median_synchronized_complete_step_wall_s":statistics.median(
                [x["values"]["synchronized_complete_step_wall_s"] for x in trace]),
            "max_gpu_training_memory_bytes":{k:max(r["values"]["gpu_memory"]["peak_bytes"][k] for r in trace)
                                             for k in ("allocated","reserved")},
            "total_ordered_support_occurrences":sum(occurrence_counts),
            "ordered_per_window_relation_identity_sha256":actual_plan,
            "min_per_logical_B4":min(occurrence_counts),"max_per_logical_B4":max(occurrence_counts)}


def gpu_run(args,previous,mini,util,helper,gate,gate_sha):
    start=time.monotonic()
    path=args.output
    passport=path/"gate.json"
    if passport.exists():
        need(sha(passport)==gate_sha,"A different signed coverage run owns this path.")
    else:
        with passport.open("xb") as stream:
            stream.write(args.gate.read_bytes())
    result={"status":"failed"}
    budget=None
    try:
        budget=util.Budget(path/"budget.jsonl",gate_sha,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        prior=mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        minilm=verify_minilm_control(args,util,gate,previous)
        used=prior["charged_native_wall_s"]+minilm["charged_native_wall_s"]
        need(gate["limits"]["initial_pilot_prior_gpu_s"]>=used,"Earlier matched control time is missing from admission.")
        verified=helper.verify_inputs(args)
        gpu=util.verify_physical_gpu(args,helper,gate)
        base,native,_,_,runtime,plan,bundle=previous.setup(args,util,helper,gpu)
        need(util.digest(plan)==PLAN and base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA and
             all(runtime[k]==value==minilm["prior_runtime_numeric_fields"][k]
                 for k,value in prior["prior_runtime_numeric_fields"].items()),
             "Same physical-device model, AMP or software identity differs from paired controls.")
        physical=runtime.pop("gpu")["selected"]
        hardware={k:physical[k] for k in ("name","driver_version","memory.total","compute_cap")}
        hardware["fingerprint_sha256"]=util.gpu_fingerprint(physical)
        runtime.pop("pid",None)
        identity={"gate_sha256":gate_sha,"schema":EXECUTION,"model_teacher_sha256":util.EXPECTED_TEACHER_CUDA,
                  "initialization_sha256":util.EXPECTED_INIT,"registered_utility_plan_sha256":PLAN,
                  "fit_tape_sha256":plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"],
                  "development_ownership_sha256":plan["development"]["ownership_sha256"],
                  "runtime":runtime,"device":hardware,"method":RECIPE,"coefficient":4,
                  "prior_utility_meta":prior,"prior_minilm_meta":minilm}
        if (path/"identity.json").exists():
            need(read(path/"identity.json")==identity,"Matched coverage resume identity changed.")
        else:
            helper.write_json(path/"identity.json",identity)
            helper.write_json(path/"provenance.json",{"bound_inputs":verified,"argv":[sys.executable,*sys.argv]})
        trial=bundle[-1]["candidate_trig_r1"]
        fit=util.fit_arm(args,helper,base,pair_support.instrumented(base,native),budget,plan,
                        (*bundle[:-1],{ARM:trial}),ARM,util.digest(identity))
        need(budget.attempts==127 and budget.eval_attempted==118080 and
             base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA,
             "Final coverage budget, development target ownership, or teacher identity differs.")
        result={"status":"complete","arm":fit,"historical_control_refits":0,"coefficient":4,
                "measured_training_cost":summarize_training(args,util,bundle,base,fit)}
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("cpu-dry","gpu"),required=True)
    for key in ("base-root","input-root","utility-root","minilm-root","receipt-helpers","efficiency-runner","output"):
        p.add_argument("--"+key,required=True,type=Path)
    for key in ("validation-projection","prior-utility-dir","prior-minilm-dir","gate","stop-file","protocol",
                "independent-review","cpu-receipt"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--gate-sha256")
    p.add_argument("--owner-id")
    p.add_argument("--cpu-core",type=int,default=4)
    p.add_argument("--device-policy",choices=("rtx4070-laptop",),default="rtx4070-laptop")
    p.add_argument("--segment-minutes",type=float,default=15)
    args=p.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,key,value.resolve())
    previous,mini,util,helper=dependencies(args)
    release=(args.validation_projection,args.prior_utility_dir,args.prior_minilm_dir,args.gate,args.stop_file,
             args.protocol,args.independent_review,args.cpu_receipt,args.gate_sha256,args.owner_id)
    if args.mode=="gpu":
        if not all(release) or not 0<args.segment_minutes<=15:
            p.error("GPU requires the signed plan and numeric gate, both closed controls, and <=15 wall minutes.")
        gate,gate_sha=gate_for(args,util,helper)
        args.output.mkdir(parents=True,exist_ok=True)
        with ExitStack() as stack:
            stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
            stack.enter_context(util.lock(args.output/".coverage-writer.lock"))
            latest=args.output/"latest-run-status.json"
            if latest.exists() and read(latest)["status"]=="complete":
                need(read(latest)["gate_sha256"]==gate_sha,"The existing terminal used another grant.")
                print("The single coverage fit already completed.")
                return 0
            return gpu_run(args,previous,mini,util,helper,gate,gate_sha)
    if any(release):
        p.error("CPU dry uses only fit inputs and no live gate, existing evaluations or development projection.")
    args.output.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic()
    try:
        proof=check_fit.fit_only_check(args,util,helper)
        proof.update(status="complete")
        code=0
    except Exception:
        proof={"status":"failed","error":traceback.format_exc(),"optimizer_updates":0,"development_scores":0,
               "development_loaded":False}
        code=1
    here=Path(__file__).resolve().parent
    proof.update(source_sha256={key:sha(here/key) for key in ("run_cover.py","pair_support.py","check_fit.py")},
                 argv=[sys.executable,*sys.argv],whole_invocation_wall_s=time.monotonic()-begin,exit_code=code)
    helper.write_json(args.output/"cpu-dry.json",proof)
    print(json.dumps({"status":proof["status"],"receipt_sha256":sha(args.output/"cpu-dry.json")}))
    return code


if __name__=="__main__":
    raise SystemExit(main())
