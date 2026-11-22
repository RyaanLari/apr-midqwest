"""Run one authorized equal-token paired suffix, restoring the exact original warm state twice."""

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

from native_suffix import check_dose,fit_arm,need

EXECUTION="W2-WARM-R1-SUFFIX"
METHOD="late-native-sparse-r1-lambda4-from-common-kd-step127"
SEED=209837
ARMS=("warm_ordinary_kd","warm_sparse_r1_lambda4")
FULL="686e742c076dc2e83a90c3bf9f7d757372d88f03c0fd40a6dcbc51995e12b23f"
PREFIX="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
SUFFIX="cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b"
FIRST="7a3de87fee9188d6fe1a2140fb8bf4eafb2f3ea21f600bfaf10176ff630cfaa9"
OWNERS="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
ARCHIVE="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
START_STUDENT="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"
DISK_FREE=1610612736
HERE=Path(__file__).resolve().parent
GMATCH={"run_gmatch.py":"1182378a44a95002204f2a0ae4718b94f5bb3c8ff395ba5934e14eec29da0476",
        "native_fit.py":"d7e2acb956f3efb847a3c9880f6659b17c279aca415fab88dbc1a12789cbb7bb"}
PINS={
 "registration":"5196c7ebc8f28ad048207473933c0956721387f0712fe2a02dde90bb60a3391a",
 "restore.py":"a9a4397d22f408dbe0da0f5d857d8ccf0f9e8dabdaea64338fc221725ce458cb",
 "suffix_witness.json":"19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458",
 "warm-probe":"3528284e96d58966f8f1822dda0f2d0021bb91042483157aed1b7d77e3555cc9",
 "warm-review":"60a94e0cdee9db77c1f76308fcce7738c9328dc3d417f48348b033c0d132db49",
 "row-l2-terminal":"1cff0a772e5555e3b2a1b2bacfbaf596c2e67ce7bd40b5e6e5e1edb1704d7601",
 "row-l2-review":"2dcd1a935062ee3017c0ff078c5b654344edae9aac6bad0179c01dfeb0b6e79d",
 "host-preflight":"2e095c835e7454fbec6870e1bc09a4d53743e89dce9f0d054e511296da4e5601"}


def sha(path):
    with Path(path).open("rb") as data:
        return hashlib.file_digest(data,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    sys.modules[name]=result
    spec.loader.exec_module(result)
    return result


def helpers(args):
    for name,want in GMATCH.items():
        need(sha(args.gmatch_root/name)==want,"Historical runtime custody source changed.")
    sys.path.insert(0,str(args.gmatch_root))
    custody=module(args.gmatch_root/"run_gmatch.py","warm_continuation_custody")
    mini,util,helper=custody.helpers(args)
    return mini,util,helper


def approve(args, util, helper):
    gate=read(args.gate)
    gate_sha=sha(args.gate)
    files={"registration":args.protocol,"restore.py":args.restore_verifier,"suffix_witness.json":args.suffix_witness,
           "warm-probe":args.warm_probe,"warm-review":args.warm_review,"row-l2-terminal":args.row_l2_terminal,
           "row-l2-review":args.row_l2_review,"host-preflight":args.host_preflight}
    need(all(sha(files[k])==v for k,v in PINS.items()),"Canonical protocol, witness or predecessor bytes differ.")
    source={"run_suffix.py":sha(__file__),"native_suffix.py":sha(HERE/"native_suffix.py"),
            **PINS,**GMATCH,"amp_observer.py":sha(args.amp_observer)}
    need(gate_sha==args.gate_sha256 and gate["schema"]=="W2-WARM-R1-SUFFIX-gate-v1" and
         gate["status"]=="authorized" and gate["execution_id"]==EXECUTION and gate["method"]==METHOD
         and gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT
         and gate["seed"]==SEED and tuple(gate["arms_in_order"])==ARMS
         and gate["prefix_checkpoint_sha256"]==ARCHIVE and gate["complete_tape_sha256"]==FULL
         and gate["suffix_tape_sha256"]==SUFFIX and gate["development_ownership_sha256"]==OWNERS
         and gate["paid_compute"] is False and gate["protected_lanes"] is False
         and gate["source_sha256"]==source,"Separate authorized warm suffix gate with exact sources required.")
    independent=gate["independent_review"]
    signed=read(args.independent_review)
    need(sha(args.independent_review)==independent["file_sha256"] and independent["reviewer"]
         and independent["commit"] and signed["decision"]=="accepted_warm_suffix_source"
         and signed["source_sha256"]==source,"Exact independent source/score review is required.")
    warm=read(args.warm_probe)
    warm_review=read(args.warm_review)
    prior=read(args.row_l2_terminal)
    prior_review=read(args.row_l2_review)
    host=read(args.host_preflight)
    need(warm["eligible_for_separate_suffix_ticket"] is True and warm["retained_checkpoint_sha256"]==ARCHIVE
         and warm["actual_training_updates"]==warm["dev_score_tokens"]==0
         and warm_review["decision"]=="eligible_for_separate_paired_suffix_ticket" and warm_review["positive"]==4
         and prior["exit_code"]==prior["remaining_job_processes"]==0 and prior["status"]=="complete"
         and prior_review["decision"]=="accepted_scoped_one_seed_development_endpoint"
         and host["absent_before"] is True and host["absent_after"] is True
         and not host["nvidia_smi_compute_pids"] and host["checkpoint_sha256"]==ARCHIVE,
         "Warm CPU qualification, previous actual GPU closure or exclusive device preflight is absent.")
    owner=gate["owner"]
    env=os.environ.get("CODEX_THREAD_ID")
    need(args.owner_id==owner["native_thread_id"]==host["native_owner"] and (not env or env==args.owner_id)
         and owner["machine_node_sha256"]==util.machine_fingerprint()==host["machine_node_sha256"]
         and gate["approved_output_path_sha256"]==util.output_fingerprint(args.output)==host["approved_output_path_sha256"]
         and args.output.name==EXECUTION and gate["logical_cpu"]==args.cpu_core==4 and gate["owner_custody_ref"]
         and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU",
         "Unmatched original device, exclusive owner or fresh output path.")
    lim=gate["limits"]
    numeric=("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","reserve_drain_s")
    need(lim["max_utility_updates"]==262 and lim["max_arm_precharges"]==131 and lim["max_arm_applied"]==127
         and lim["max_arm_amp_skips"]==4 and lim["max_evaluation_targets"]==236160
         and lim["max_arm_evaluation_targets"]==118080 and lim["minimum_disk_free_bytes"]==DISK_FREE
         and all(type(lim[k]) in (float,int) and math.isfinite(lim[k]) and lim[k]>=0 for k in numeric)
         and lim["max_utility_wall_s"]==300 and 30<=lim["reserve_drain_s"]<=60
         and prior["updated_wave_gpu_s"]==508.7692274000728
         and prior["updated_wave_gpu_s"]<=lim["initial_pilot_prior_gpu_s"]<=lim["campaign_prior_gpu_s"]
         and lim["campaign_prior_gpu_s"]+lim["max_utility_wall_s"]<=14400
         and lim["initial_pilot_prior_gpu_s"]+lim["max_utility_wall_s"]<=3600,
         "Hard wall, prior charge, update, skip or scorer bounds differ.")
    need(args.checkpoint==(args.prior_utility_dir/"ordinary_kd"/"student.latest.pt").resolve()
         and not args.output.is_relative_to(args.prior_utility_dir) and
         args.checkpoint.stat().st_size==364172123 and sha(args.checkpoint)==ARCHIVE,
         "Original warm checkpoint or new-output separation differs.")
    return gate,gate_sha


def run(args,mini,util,helper,gate,gate_sha):
    start=time.perf_counter()
    path=args.output
    result={"status":"failed"}
    budget=None
    try:
        with (path/"gate.json").open("xb") as f:
            f.write(args.gate.read_bytes())
        budget=util.Budget(path/"budget.jsonl",gate_sha,gate["limits"],5,args.stop_file)
        budget.guard()
        need(shutil.disk_usage(path).free>=DISK_FREE,"Free disk cannot hold both final checkpoints and atomic temporary.")
        prior=mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        inputs=helper.verify_inputs(args)
        selected=util.verify_physical_gpu(args,helper,gate)
        base,_,_,_,_,native=helper.load_native(args.base_root)
        runtime=helper.bind(args,base,selected)
        args.device="cuda"
        plan,bundle=util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
            args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"dose",None)
        tape=bundle[6]
        need(plan["seed"]==SEED and plan["development"]["ownership_sha256"]==OWNERS and
             plan["development"]["owned_targets"]==118080 and plan["development"]["groups"]==28
             and (base.digest(tape),base.digest(tape[:127]),base.digest(tape[127:]),base.digest(tape[127]))
                   ==(FULL,PREFIX,SUFFIX,FIRST)
             and base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA
             and all(runtime[k]==v for k,v in prior["prior_runtime_numeric_fields"].items()),
             "Exact suffix, teacher, scorer, source or device/runtime differs.")
        data=read(args.suffix_witness)
        expected=data["rows"]
        check_dose(base,tape,bundle[5],expected)
        restore=module(args.restore_verifier,"warm_frozen_restore_verifier")
        observer=module(args.amp_observer,"warm_original_amp_observer")
        hardware=runtime.pop("gpu")["selected"]
        device={k:hardware[k] for k in ("name","driver_version","memory.total","compute_cap")}
        device["fingerprint_sha256"]=util.gpu_fingerprint(hardware)
        runtime.pop("pid",None)
        identity={"execution_id":EXECUTION,"gate_sha256":gate_sha,"native_commit":helper.BASE,
            "source_checkpoint_sha256":ARCHIVE,"source_student_tensor_sha256":START_STUDENT,
            "teacher_tensor_sha256":util.EXPECTED_TEACHER_CUDA,"seed":SEED,"prefix_sha256":PREFIX,
            "suffix_sha256":SUFFIX,"full_fit_tape_sha256":FULL,"development_ownership_sha256":OWNERS,
            "device":device,"runtime":runtime,"arms":ARMS}
        helper.write_json(path/"identity.json",identity)
        helper.write_json(path/"provenance.json",{"identity":identity,"prior_utility":prior,"model_inputs":inputs,
                         "source_sha256":gate["source_sha256"],"argv":[sys.executable,*sys.argv]})
        helper.write_json(path/"legacy-dose-construction-plan.json",plan)
        arms=(bundle[-1]["ordinary_kd"],replace(bundle[-1]["registered_trig_r1"],relation_coefficient=4.))
        need([(a.family,a.slot,a.beta,a.temperature,a.scale,a.relation_coefficient) for a in arms]==
             [("ordinary_kd",3,.5,2,1,0),("trig_r1",0,.5,2,1,4)],"Native objective factors changed.")
        helper.write_json(path/"execution-plan.json",{"execution_id":EXECUTION,"seed":SEED,
                     "original_checkpoint_sha256":ARCHIVE,"original_restore_separately_per_arm":True,
                     "arms_in_order":[{"arm":name,"family":a.family,"slot":a.slot,"beta":a.beta,
                         "temperature":a.temperature,"relation_coefficient":a.relation_coefficient,"scale":a.scale}
                         for name,a in zip(ARMS,arms,strict=True)],
                     "prefix_steps_and_targets":[127,32976],"suffix_applied_steps_and_targets_each":[127,32779],
                     "final_endpoint_step_and_targets_each":[254,118080],"precharges_each":131,
                     "precharges_total":262,"score_targets_total":236160,"outer_cap_s":300})
        results=[]
        initial=None
        for arm,trial in zip(ARMS,arms,strict=True):
            receipt,attestation=fit_arm(args,util,helper,base,native,observer,restore,budget,plan,bundle,
                                         expected,arm,trial,initial,util.digest(identity))
            if initial is None:
                initial=attestation
            results.append(receipt)
        need(budget.attempts==sum(a["physical_suffix_attempts"] for a in results)<=262
             and budget.eval_attempted==236160 and sha(args.checkpoint)==ARCHIVE
             and base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA,
             "Aggregate cost, scorer population or frozen original files changed.")
        result={"status":"complete","role":"one paired equal-token warm suffix at seed 209837",
                "same_source_restores":2,"source_restore_sha256":initial["restore_sha256"],
                "scientific_suffix_updates_total":254,"scientific_suffix_owned_tokens_total":65558,
                "actual_fit_attempts":budget.attempts,"development_owned_targets_total":budget.eval_attempted,
                "prior_control_refits":0,"calibration_anchors":0,"arms":results}
    except util.Paused as error:
        result={"status":"paused","reason":str(error)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"])
        result.update(execution_id=EXECUTION,gate_sha256=gate_sha,finished_utc=util.utc(),pid=os.getpid(),
                      native_invocation_wall_s=time.perf_counter()-start)
        helper.write_json(path/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(path)}),flush=True)
    return int(result["status"]=="failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","gpu"),required=True)
    names=("base-root","input-root","utility-root","minilm-root","gmatch-root","efficiency-runner",
        "validation-projection","output","prior-utility-dir","checkpoint","protocol","restore-verifier",
        "suffix-witness","warm-probe","warm-review","row-l2-terminal","row-l2-review","host-preflight",
        "gate","independent-review","stop-file","amp-observer","fit-witness")
    for name in names:
        p.add_argument("--"+name,type=lambda v:Path(v).resolve())
    p.add_argument("--owner-id")
    p.add_argument("--gate-sha256")
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":EXECUTION,"arms":ARMS,"first_scientific_step":128,
                         "final_scientific_step":254,"suffix_targets_per_arm":32779,"cold_calibration":False}))
        return 0
    if not all(getattr(args,n.replace("-","_")) for n in names) or not args.owner_id or not args.gate_sha256:
        p.error("An exact input set and separate positive supervised gate are required.")
    mini,util,helper=helpers(args)
    gate,gate_sha=approve(args,util,helper)
    with ExitStack() as leases:
        leases.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
        args.output.mkdir(exist_ok=False)
        leases.enter_context(util.lock(args.output/".warm-suffix-writer.lock"))
        return run(args,mini,util,helper,gate,gate_sha)


if __name__=="__main__":
    raise SystemExit(main())
