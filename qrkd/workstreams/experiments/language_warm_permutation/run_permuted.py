"""One separately gated warm sparse-R1 fit with a fixed detached donor-vector assignment."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

from route import capture_bank,native_displaced,need,same_assignment_witness

EXECUTION="W2-WARM-PERM-R1"
ARM="warm_sparse_r1_permuted"
ASSIGNMENT="5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519"
ORIGINAL_RESTORE="01558f3b1836f3c0583daf8c459010346946fcdda529b3d9664273675c4d3ef4"
PRIOR_GPU=639.0812273999909
CLOSED_INITIAL_PILOT_S=249.47322739998344
HOST_PREFLIGHT="2fe483454124d684e7b6c8a81ea5498f41a6b87388164936c890081592a364ce"
HERE=Path(__file__).resolve().parent
WARM={
 "run_suffix.py":"349c61a44a00eaf01ff5feb615e4f6640dd5b11b8bf2be2759304e4713f50467",
 "native_suffix.py":"bff9af23cefd34addf6af756170396a64f12b516b1189611339e471f001df3fd"}
CONTROLS={
 "gate.json":"6ad5d8bcb23f1829437ac04df09b3f54427f12e2f528ec85d89ef391c610d8fb",
 "identity.json":"376e877ef239a59a575f3c9ab54e9a972029b9220144962020533b360684652d",
 "latest-run-status.json":"1b552759932e4f15d6ac7d0859ab5b62a472981298f52dc1f6fa95db7eeac6b0",
 "warm_ordinary_kd/endpoint-0254.json":"686d8b524bd54848188841272da6cb263e8b655946d0c7786cdb4cce0bb513c3",
 "warm_sparse_r1_lambda4/endpoint-0254.json":"b28b9ed102be6a0843cfa7d9b76bb6a184d4be04257ea19a36f075775ebeac8f",
 "warm_ordinary_kd/restore.json":"e86a60d05f5357441cbc2f066fb8a586a83591fadf8335a68752f3c4bfb040c2",
 "warm_sparse_r1_lambda4/restore.json":"e86a60d05f5357441cbc2f066fb8a586a83591fadf8335a68752f3c4bfb040c2",
}
PINS={
 "registration":"1426f997bb152c7a1d4655ba55a0f245e7fd9f0f478175aef7e36c2182719f1e",
 "target_bank.py":"b617002b1c548ea73e7ce821a9c9e9a3a87719a4c4cd94e751ea0f105e28325e",
 "suffix_witness.json":"19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458",
 "restore.py":"a9a4397d22f408dbe0da0f5d857d8ccf0f9e8dabdaea64338fc221725ce458cb",
 "intact_first_progress":"68995502a64f1c1fd2b234d94e7377af23e83027e55bf1b4f1ed91e047034ca2",
 "prior_warm_terminal_review":"87591cd18bceb767ec098e2caa0089947c7c5cc2705733784f76b5744c38476b"}


def sha(path):
    with Path(path).open("rb") as data:
        return hashlib.file_digest(data,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj


def dependencies(args):
    for name,h in WARM.items():
        need(sha(args.warm_source/name)==h,"Original warm native custody/fitter source differs.")
    sys.path.insert(0,str(args.warm_source))
    warm=module(args.warm_source/"run_suffix.py","permutation_original_warm_transport")
    import native_suffix
    need(Path(native_suffix.__file__).resolve()==args.warm_source/"native_suffix.py","Wrong original warm fitter import.")
    return warm,native_suffix,*warm.helpers(args)


def approve(args,warm,util,helper):
    gate=read(args.gate)
    raw_sha=sha(args.gate)
    paths={"registration":args.protocol,"target_bank.py":args.target_bank,"suffix_witness.json":args.suffix_witness,
           "restore.py":args.restore_verifier,"intact_first_progress":args.intact_first_progress,
           "prior_warm_terminal_review":args.prior_warm_review}
    need(all(sha(path)==PINS[key] for key,path in paths.items()),"Immutable registration, bank, or earlier warm proof differs.")
    source={"run_permuted.py":sha(__file__),"route.py":sha(HERE/"route.py"),**PINS,**WARM,
            "amp_observer.py":sha(args.amp_observer)}
    need(raw_sha==args.gate_sha256 and gate["schema"]=="W2-WARM-PERM-R1-gate-v1" and gate["status"]=="authorized"
         and gate["execution_id"]==EXECUTION and gate["arm"]==ARM and gate["seed"]==209837
         and gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT
         and gate["prefix_checkpoint_sha256"]==warm.ARCHIVE and gate["suffix_tape_sha256"]==warm.SUFFIX
         and gate["development_ownership_sha256"]==warm.OWNERS and gate["assignment_sha256"]==ASSIGNMENT
         and gate["source_sha256"]==source and gate["paid_compute"] is False and gate["protected_lanes"] is False,
         "Separately signed one-arm intervention gate is required.")
    reviewer=gate["independent_review"]
    signed=read(args.independent_review)
    need(sha(args.independent_review)==reviewer["file_sha256"] and reviewer["commit"] and reviewer["reviewer"]
         and signed["decision"]=="accepted_warm_permutation_source" and signed["source_sha256"]==source,
         "The independently checked permutation source bytes differ.")
    owner=gate["owner"]
    host=read(args.host_preflight)
    env=os.environ.get("CODEX_THREAD_ID")
    need(owner["native_thread_id"]==args.owner_id and (not env or env==args.owner_id)
         and owner["machine_node_sha256"]==util.machine_fingerprint()
         and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU"
         and gate["approved_output_path_sha256"]==util.output_fingerprint(args.output)
         and args.output.name==EXECUTION and gate["logical_cpu"]==args.cpu_core==4 and gate["owner_custody_ref"]
         and sha(args.host_preflight)==gate["verified_host_preflight_sha256"]==HOST_PREFLIGHT
         and host["packet"]==EXECUTION and host["native_owner"]==args.owner_id and host["gpu_feeder"]==4
         and host["absent_before"] is True and host["absent_after"] is True and not host["nvidia_smi_compute_pids"]
         and host["approved_output_path_sha256"]==gate["approved_output_path_sha256"],
         "One original remote owner, actual adapter and fresh path required.")
    lim=gate["limits"]
    metered=("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","reserve_drain_s")
    need(lim["max_utility_updates"]==131 and lim["max_applied_updates"]==127 and lim["max_amp_skips"]==4
         and lim["max_evaluation_targets"]==118080 and lim["max_utility_wall_s"]==300
         and all(type(lim[k]) in (float,int) and math.isfinite(lim[k]) and lim[k]>=0 for k in metered)
         and 30<=lim["reserve_drain_s"]<=60 and lim["initial_pilot_prior_gpu_s"]==CLOSED_INITIAL_PILOT_S
         and PRIOR_GPU<=lim["campaign_prior_gpu_s"] and lim["campaign_prior_gpu_s"]+300<=14400,
         "Hard 300s, scientific/physical or cumulative bounds differ.")
    need(args.checkpoint==(args.prior_utility_dir/"ordinary_kd"/"student.latest.pt").resolve()
         and not args.output.is_relative_to(args.prior_utility_dir) and not args.output.is_relative_to(args.prior_warm_dir)
         and args.checkpoint.stat().st_size==364172123 and sha(args.checkpoint)==warm.ARCHIVE,
         "Wrong warm donor file or source/output separation.")
    need(read(args.prior_warm_review)["decision"]=="accepted_paired_warm_suffix_endpoint_no_advancement"
         and all(sha(args.prior_warm_dir/name)==h for name,h in CONTROLS.items()),
         "The two existing warm comparator and restore receipts differ.")
    return gate,raw_sha


def run(args,deps,gate,gate_sha):
    warm,fit,mini,util,helper=deps
    start=time.perf_counter()
    out=args.output
    result={"status":"failed"}
    budget=None
    try:
        with (out/"gate.json").open("xb") as f:
            f.write(args.gate.read_bytes())
        budget=util.Budget(out/"budget.jsonl",gate_sha,gate["limits"],5,args.stop_file)
        budget.guard()
        need(shutil.disk_usage(out).free>=805306368,"Insufficient space for one final checkpoint and its atomic temporary.")
        prior=mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        observed_prior=read(args.prior_warm_dir/"identity.json")
        checked_inputs=helper.verify_inputs(args)
        gpu=util.verify_physical_gpu(args,helper,gate)
        base,_,_,_,_,native=helper.load_native(args.base_root)
        runtime=helper.bind(args,base,gpu)
        args.device="cuda"
        plan,bundle=util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
            args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"dose",None)
        reg,_,teacher,cfg,device,batches,tape,_,slots=bundle
        need((base.digest(tape),base.digest(tape[:127]),base.digest(tape[127:]))==(warm.FULL,warm.PREFIX,warm.SUFFIX)
             and plan["development"]["ownership_sha256"]==warm.OWNERS and plan["development"]["owned_targets"]==118080
             and base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA
             and all(runtime[k]==value==observed_prior["runtime"][k] for k,value in prior["prior_runtime_numeric_fields"].items()),
             "Same actual teacher, source schedule, AMP runtime or original public evaluator differs.")
        trial=replace(slots["registered_trig_r1"],relation_coefficient=4.)
        witness=read(args.suffix_witness)["rows"]
        fit.check_dose(base,tape,batches,witness)
        api=module(args.target_bank,"original_deterministic_permutation_bank")
        assignment=api.make_plan(args.suffix_witness)
        need(assignment["plan_sha256"]==ASSIGNMENT,"Origin-target permutation differs.")
        teacher_fp=base.model_digest(teacher)
        observer=module(args.amp_observer,"warm_permutation_original_amp")
        restore_api=module(args.restore_verifier,"warm_permutation_original_restore")
        torch=base.torch
        rng=observer.rng_state(torch,device)
        helper.write_json(out/"assignment-plan.json",assignment)
        with torch.random.fork_rng(devices=[device.index]):
            bank,bank_receipt=capture_bank(base,native,helper,budget,api,assignment,bundle,trial,out)
        need(observer.rng_hashes(rng)==observer.rng_hashes(observer.rng_state(torch,device))
             and base.model_digest(teacher)==teacher_fp,"The fit-only target prepass changed teacher or generators.")
        need(bank_receipt["active"]==126 and bank_receipt["cross_article"]==111 and
             bank_receipt["vector_marginals_equal"] and bank_receipt["edge_role_marginals_equal"],
             "The detached permutation does not preserve the fixed correspondence measure.")
        hw=runtime.pop("gpu")["selected"]
        device_row={k:hw[k] for k in ("name","driver_version","memory.total","compute_cap")}
        device_row["fingerprint_sha256"]=util.gpu_fingerprint(hw)
        need(device_row==observed_prior["device"],"The run must use the original physical peer GPU.")
        runtime.pop("pid",None)
        identity={"execution_id":EXECUTION,"gate_sha256":gate_sha,"seed":209837,"device":device_row,"runtime":runtime,
                  "source_checkpoint_sha256":warm.ARCHIVE,"required_warm_restore_sha256":ORIGINAL_RESTORE,
                  "teacher_tensor_sha256":teacher_fp,"assignment_sha256":ASSIGNMENT,
                  "target_bank_file_sha256":sha(out/"target-bank.json"),"original_controls":CONTROLS,
                  "suffix_tape_sha256":warm.SUFFIX,"development_ownership_sha256":warm.OWNERS}
        helper.write_json(out/"identity.json",identity)
        helper.write_json(out/"provenance.json",{"model_inputs":checked_inputs,"prior_utility":prior,
                                                 "source_sha256":gate["source_sha256"],"argv":[sys.executable,*sys.argv]})
        helper.write_json(out/"execution-plan.json",{
            "arm":ARM,"objective":"native warm task plus KD with only teacher auxiliary vector permuted",
            "lambda":4.,"source_step":127,"new_fit_steps":127,"new_fit_targets":32779,"final_scorer_step":254,
            "relational_ordered_pairs":504,"development_targets":118080,"control_refits":0,"bank_prepass_forwards":126})
        align0=bank_receipt["rows"][0]
        def verify_before_fit(path,student,optimizer,scaler,cpu_rng,cuda_rng):
            actual=restore_api.verify_initial_state(path,student,optimizer,scaler,cpu_rng,cuda_rng)
            need(actual["restore_sha256"]==ORIGINAL_RESTORE and budget.attempts==budget.eval_attempted==0,
                 "Warm origin differs or the fit began before same-assignment parity.")
            budget.guard()
            diagnostic=same_assignment_witness(base,native,observer,student,teacher,optimizer,scaler,batches[127],cfg.eos_token_id,
                       reg["native_training"]["language"],reg["losses"],trial,assignment["rows"][0],align0,device)
            helper.write_json(out/"same-assignment-fit-only.json",diagnostic)
            return actual
        check=SimpleNamespace(verify_initial_state=verify_before_fit)
        native_control=native_displaced(base,native,bank,assignment,bank_receipt,batches)
        first_historical=read(args.intact_first_progress)["first_applied_event"]["values"]
        prior_step=native_control.train_update
        def verified_first_step(*arguments):
            observed=prior_step(*arguments)
            if arguments[4] is batches[127]:
                need(all(observed[key]==first_historical[key] for key in ("task_ce_sum","kd_sum","valid_targets")),
                     "The actual first full B4 task and ordinary-KD teacher targets differ from the intact warm trajectory.")
            return observed
        native_control.train_update=verified_first_step
        trained,restored=fit.fit_arm(args,util,helper,base,native_control,observer,check,budget,plan,bundle,
                                      witness,ARM,trial,None,util.digest(identity))
        need(trained["source_restore_sha256"]==restored["restore_sha256"]==ORIGINAL_RESTORE
             and trained["applied_suffix_steps"]==127 and trained["owned_suffix_targets"]==32779
             and trained["native_sparse_occurrences"]==504 and budget.eval_attempted==118080
             and base.model_digest(teacher)==teacher_fp and sha(args.checkpoint)==warm.ARCHIVE
             and all(sha(args.prior_warm_dir/name)==expected for name,expected in CONTROLS.items()),
             "New-arm scope, original checkpoint, teacher freeze or original control receipts changed.")
        result={"status":"complete","arm":trained,"historical_control_refits":0,
                "target_bank_sha256":identity["target_bank_file_sha256"],"assignment_sha256":ASSIGNMENT}
    except util.Paused as reason:
        result={"status":"paused","reason":str(reason)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"])
        result.update(execution_id=EXECUTION,gate_sha256=gate_sha,finished_utc=util.utc(),pid=os.getpid(),
                      whole_invocation_wall_s=time.perf_counter()-start)
        helper.write_json(out/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(out)}),flush=True)
    return int(result["status"]=="failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","gpu"),required=True)
    keys=("base-root","input-root","utility-root","minilm-root","gmatch-root","efficiency-runner","warm-source",
          "validation-projection","output","prior-utility-dir","prior-warm-dir","checkpoint","protocol","suffix-witness",
          "restore-verifier","target-bank","intact-first-progress","prior-warm-review","host-preflight",
          "gate","independent-review","amp-observer","fit-witness","stop-file")
    for key in keys:
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--owner-id")
    p.add_argument("--gate-sha256")
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":EXECUTION,"arm":ARM,"assignment":ASSIGNMENT,
                          "one_fresh_native_127_step_fit":True,"no_control_refits":True}))
        return 0
    if not all(getattr(args,k.replace("-","_")) for k in keys) or not args.gate_sha256 or not args.owner_id:
        p.error("A reviewed bank and original artifacts plus a separate positively authorized 300s native gate are required.")
    deps=dependencies(args)
    warm,_,_,util,helper=deps
    gate,gate_sha=approve(args,warm,util,helper)
    with ExitStack() as stack:
        stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
        args.output.mkdir(exist_ok=False)
        stack.enter_context(util.lock(args.output/".warm-permutation-writer.lock"))
        return run(args,deps,gate,gate_sha)


if __name__=="__main__":
    raise SystemExit(main())
