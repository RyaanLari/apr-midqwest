"""Execute the independently released sparse R1 gradient-strength control."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from native_fit import need, train_one

EXECUTION = "W2-GMATCH-R1"
ARM = "strength_matched_sparse_r1"
METHOD = "native-sparse-r1-four-anchor-coverage-gradient-norm"
PLAN = "54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
MINI = {"run_minilm.py":"9ba5dd9f12d2f22e92c5a1d150334caf3c26061400a4121d3ad80f68998e173d",
        "adapter.py":"0be99176a41061659512e4884c469fdf9cabfaff0b47e4514eb6fc5d1005097c"}
OBSERVER = "b7e64f59a7a7623b68ace33b457d33e85c7dde5b33a0f2d582a0d04631ac5753"
WITNESS = "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
COVER_GATE = "1f4c202057a8408fbce5f56a1f9985d198c44f95c451f684ac446ab8ad823fdc"
CALIBRATION_SHA = "92ca32824768244d2860e6af52c583d344449c4b1c2e367518f5d3eb6d05e56f"
PROTOCOL_SHA = "a7710e19730e80557aecca767338bf370307122788ad325c4310fcbd164eb7aa"
PRIOR_OUTER_S = 412.2692274000728
HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def helpers(args):
    for name, expected in MINI.items():
        need(sha(args.minilm_root/name)==expected, "Frozen MiniLM custody helper changed.")
    sys.path.insert(0,str(args.minilm_root))
    mini = module(args.minilm_root/"run_minilm.py","gmatch_frozen_custody")
    need(Path(mini.adapter.__file__).resolve()==args.minilm_root/"adapter.py","Wrong custody module dependency.")
    util = mini.utility_helpers(args.utility_root)
    need(sha(args.amp_observer)==OBSERVER and sha(args.fit_witness)==WITNESS, "Frozen fit/AMP witness changed.")
    return mini,util,util.load_efficiency(args.efficiency_runner)


def gate_for(args, util, helper):
    gate, gate_hash = read(args.gate), sha(args.gate)
    need(gate_hash==args.gate_sha256 and gate["schema"]=="W2-GMATCH-R1-gate-v1"
         and gate["status"]=="authorized" and gate["execution_id"]==EXECUTION and gate["method"]==METHOD
         and gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT
         and gate["registered_utility_plan_sha256"]==PLAN and gate["fit_tape_sha256"]==TAPE
         and gate["development_ownership_sha256"]==OWNERS and gate["paid_compute"] is False
         and gate["protected_lanes"] is False, "A separate approved W2-GMATCH-R1 grant is required.")
    source=gate["source_sha256"]
    need(source["calibration.py"]==CALIBRATION_SHA and source["protocol"]==PROTOCOL_SHA,
         "The registered calibration or protocol bytes differ.")
    for key,path in (("run_gmatch.py",Path(__file__)),("native_fit.py",HERE/"native_fit.py"),
                     ("calibration.py",args.calibration),("protocol",args.protocol)):
        need(source[key]==sha(path),f"Authorized source changed: {key}")
    review = gate["independent_review"]
    review_bytes = read(args.independent_review)
    need(sha(args.independent_review)==review["file_sha256"] and review["commit"] and review["reviewer"]
         and review_bytes["decision"]=="accepted_strength_match_source"
         and review_bytes["source_sha256"]==source, "Signed independent source review differs.")
    owner = gate["owner"]
    env = os.environ.get("CODEX_THREAD_ID")
    need(owner["native_thread_id"]==args.owner_id and (not env or env==args.owner_id)
         and owner["machine_node_sha256"]==util.machine_fingerprint()
         and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU"
         and gate["approved_output_path_sha256"]==util.output_fingerprint(args.output)
         and gate["owner_custody_ref"] and gate["logical_cpu"]==args.cpu_core==4
         and args.output.name==EXECUTION, "The unique remote owner, GPU, logical CPU or output differs.")
    lim=gate["limits"]
    need(lim["max_utility_updates"]==131 and lim["max_applied_updates"]==127 and lim["max_amp_skips"]==4
         and lim["max_evaluation_targets"]==118080 and lim["max_calibration_anchors"]==4
         and all(type(lim[x]) in (int,float) and math.isfinite(lim[x]) and lim[x]>=0 for x in
                 ("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","reserve_drain_s"))
         and 30<=lim["reserve_drain_s"]<lim["max_utility_wall_s"]<=900
         and PRIOR_OUTER_S<=lim["initial_pilot_prior_gpu_s"] and lim["initial_pilot_prior_gpu_s"]+lim["max_utility_wall_s"]<=3600
         and lim["campaign_prior_gpu_s"]+lim["max_utility_wall_s"]<=14400
         and lim["campaign_prior_gpu_s"]>=lim["initial_pilot_prior_gpu_s"], "Compute limits differ.")
    return gate,gate_hash


def verify_cover(args, util, gate):
    path = args.prior_coverage_dir
    control = gate["prior_coverage"]
    files = control["native_files_sha256"]
    names = ("identity.json","gate.json","budget.jsonl","covered_trig_r1/optimizer-steps.jsonl")
    need(all(sha(path/name)==files[name] for name in names) and
         files["gate.json"]==control["original_gate_sha256"] and files["gate.json"]==COVER_GATE and
         control["terminal_review_ref"], "Closed coverage arm custody differs.")
    identity = read(path/"identity.json")
    earlier = read(path/"gate.json")
    owner = gate["owner"]
    need(identity["schema"]=="W2-COVER-R1" and identity["gate_sha256"]==files["gate.json"]
         and identity["registered_utility_plan_sha256"]==PLAN and identity["fit_tape_sha256"]==TAPE
         and identity["development_ownership_sha256"]==OWNERS and identity["coefficient"]==4
         and identity["initialization_sha256"]==util.EXPECTED_INIT and identity["model_teacher_sha256"]==util.EXPECTED_TEACHER_CUDA
         and earlier["owner"]==owner and all(identity["device"][k]==owner["gpu"][k] for k in
                    ("name","driver_version","memory.total","fingerprint_sha256")),
         "The authorized coverage fit used another adapter, tape, recipe or evaluator.")
    journal = util.records(path/"budget.jsonl")
    trace = util.records(path/"covered_trig_r1"/"optimizer-steps.jsonl")
    last = journal[-1]
    need(last["event"]=="exit" and last["status"]=="complete" and last["attempted_updates"]==127
         and last["evaluation_target_reserve"]==118080 and [x["step"] for x in trace]==list(range(1,128))
         and trace[-1]["owned_so_far"]==32976 and all(x["values"]["optimizer_applied"] for x in trace)
         and sum(x["values"]["relation"]["total_occurrences"] for x in trace)==2030
         and (path/"covered_trig_r1"/"endpoint-0127.json").is_file()
         and 0<last["total_charged_s"]<=control["actual_outer_wall_s"]<=900,
         "Covered control lacks a valid complete native lineage.")
    return {"covered_identity_sha256":files["identity.json"],"runtime":identity["runtime"],
            "actual_outer_wall_s":control["actual_outer_wall_s"],"read_prior_quality_scores":False}


class CalibrationIneligible(ValueError):
    """A full, valid four-anchor match outside the registered coefficient interval."""


def check_coefficient(result, steps):
    coefficient = result["lambda_sparse"]
    anchors = result["anchors"]
    need(len(anchors)==len(steps)==4 and [x["step"] for x in steps]==[1,2,3,4] and
         [x["anchor_index"] for x in anchors]==list(range(4)) and
         [x["window_digest"] for x in anchors]==[x["batch_sha256"] for x in steps],
         "Calibration must retain the four ordered original anchors.")
    energies = ([a["sparse_sq"] for a in anchors],[a["covered_sq"] for a in anchors])
    need(all(type(x) in (int,float) and x>0 and math.isfinite(x) for stage in energies for x in stage) and
         type(coefficient) in (int,float) and math.isfinite(coefficient) and coefficient>0,
         "The calibration contains nonpositive or nonfinite gradient energy or coefficient.")
    sparse,covered = (math.fsum(stage) for stage in energies)
    rss_ratio = (coefficient/4)*math.sqrt(sparse/covered)
    need(all(math.isfinite(x) for x in (sparse,covered,rss_ratio)) and
         math.isclose(sparse,result["sum_sparse_sq"],rel_tol=1e-12) and
         math.isclose(covered,result["sum_covered_sq"],rel_tol=1e-12) and
         math.isclose(rss_ratio,result["joint_scaled_norm_ratio"],rel_tol=1e-12) and
         abs(rss_ratio-1)<=.01, "Unreliable four-anchor aggregate strength match.")
    if not .05 <= coefficient <= 3.2:
        raise CalibrationIneligible("Device coefficient falls outside the fixed inclusive [.05, 3.2] interval.")
    return coefficient


def canonical_rows(rows):
    return json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False)


def seal_calibration(path, value, steps, write_json):
    value["eligible_for_fit"]=False
    write_json(path,value)
    check_coefficient(value,steps)
    value["eligible_for_fit"]=True
    write_json(path,value)
    return value


def calibrate(args, base, native, util, helper, plan, bundle, budget, signed_gate, witness):
    torch = base.torch
    reg, _, teacher, cfg, device, batches, _, _, slots = bundle
    output = args.output/"calibration.json"
    started = args.output/"calibration.started.json"
    if output.exists():
        sealed = read(output)
        need(sealed["signed_gate_sha256"]==signed_gate and sealed["source_sha256"]==sha(args.calibration)
             and sealed["compiled_plan_sha256"]==PLAN and sealed["optimizer_updates"]==sealed["development_scores"]==0,
             "Previously sealed calibration state changed.")
        check_coefficient(sealed,witness["steps"][:4])
        need(sealed["eligible_for_fit"] is True,"The calibration did not close as eligible.")
        return sealed
    budget.guard()
    need(not started.exists(),"An incomplete calibration already consumed its authorization.")
    module_cal = module(args.calibration,"registered_gmatch_calibration")
    student = base.initialized_student(reg["study_id"],plan["seed"],cfg,device)
    initial = base.model_digest(student)
    need(initial==util.EXPECTED_INIT and all(p.grad is None for p in student.parameters()),
         "Calibration student misses the registered starting state.")
    target = next(student.parameters()).device
    cpu_pre = torch.get_rng_state()
    cuda_pre = torch.cuda.get_rng_state(target)
    helper.write_json(started,{"signed_gate_sha256":signed_gate,"started_utc":util.utc(),"maximum_anchors":4})
    anchor_rows = []
    def anchor(row):
        need(len(anchor_rows)<4, "Calibration produced an extra anchor.")
        anchor_rows.append(row)
        util.append(args.output/"calibration-anchors.jsonl",row)
    begin = time.perf_counter()
    value = module_cal.calibrate_loaded(base,native,teacher,student,batches,reg["native_training"]["language"],
                reg["losses"],slots["candidate_trig_r1"],cfg.eos_token_id,plan["paired_stochastic_streams"]["dropout"],
                guard=budget.guard,on_anchor=anchor)
    torch.cuda.synchronize(target)
    calibration_s = time.perf_counter()-begin
    need(len(anchor_rows)==4 and canonical_rows(anchor_rows)==canonical_rows(value["anchors"]) and
         base.model_digest(student)==initial and base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA
         and all(p.grad is None for m in (student,teacher) for p in m.parameters())
         and torch.equal(torch.get_rng_state(),cpu_pre) and torch.equal(torch.cuda.get_rng_state(target),cuda_pre),
         "Calibration changed weights, teacher, gradients or random generator state.")
    # Preserve a numerical eligibility failure with zero training attempts.
    value.update(signed_gate_sha256=signed_gate,compiled_plan_sha256=PLAN,source_sha256=sha(args.calibration),
            initialization_sha256=initial,fit_tape_sha256=TAPE,training_anchor_tape=[x["batch_sha256"] for x in witness["steps"][:4]],
            four_anchor_fit_target_presentations=sum(x["owned_targets"] for x in witness["steps"][:4]),
            optimizer_updates=0,development_scores=0,elapsed_synchronized_wall_s=calibration_s)
    return seal_calibration(output,value,witness["steps"][:4],helper.write_json)


def report_ineligible(path, budget, reason):
    calibration_path=path/"calibration.json"
    sealed=read(calibration_path)
    anchors=sealed["anchors"]
    global_attempts=budget.attempts
    eval_attempts=budget.eval_attempted
    need(global_attempts==eval_attempts==0 and len(anchors)==4 and sealed["eligible_for_fit"] is False
         and not (path/ARM).exists(),"An ineligible calibration must have no fit writer or dev precharge.")
    return {"status":"ineligible","reason":str(reason),"coefficient":sealed["lambda_sparse"],
            "eligible_coefficient_interval":[.05,3.2],"calibration_anchors":len(anchors),
            "calibration_fit_target_presentations":sealed["four_anchor_fit_target_presentations"],
            "calibration_wall_s":sealed["elapsed_synchronized_wall_s"],
            "pooled_sparse_energy":sealed["sum_sparse_sq"],"pooled_covered_energy":sealed["sum_covered_sq"],
            "joint_scaled_norm_ratio":sealed["joint_scaled_norm_ratio"],"calibration_sha256":sha(calibration_path),
            "calibration_optimizer_updates":0,"scientific_fit_updates":0,"physical_fit_attempts":0,
            "scored_targets":0,"historical_control_refits":0}



def execute(args, mini, util, helper, gate, gate_hash):
    start = time.monotonic()
    path = args.output
    passport = path/"gate.json"
    if passport.exists():
        need(sha(passport)==gate_hash,"This output already belongs to another gate.")
    else:
        with passport.open("xb") as stream:
            stream.write(args.gate.read_bytes())
    budget = None
    result = {"status":"failed"}
    try:
        budget = util.Budget(path/"budget.jsonl",gate_hash,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        prior = mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        coverage = verify_cover(args,util,gate)
        need(gate["limits"]["initial_pilot_prior_gpu_s"]>=prior["charged_native_wall_s"]+coverage["actual_outer_wall_s"],
             "The prior matched device work is missing from the cumulative meter.")
        inputs=helper.verify_inputs(args)
        gpu=util.verify_physical_gpu(args,helper,gate)
        base,_,_,_,_,native=helper.load_native(args.base_root)
        runtime=helper.bind(args,base,gpu)
        args.device="cuda"
        plan,bundle=util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
            args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"weight",4.0)
        need(util.digest(plan)==PLAN and plan["seed"]==209837 and base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA
             and all(runtime[k]==val==coverage["runtime"][k] for k,val in prior["prior_runtime_numeric_fields"].items()),
             "Matched plan, frozen teacher or device/numeric runtime differs.")
        witness=read(args.fit_witness)
        need(witness["native_tape_sha256"]==TAPE and len(witness["steps"])==127 and
             all(base.digest(x)==r["batch_sha256"] for x,r in zip(bundle[6][:4],witness["steps"][:4],strict=True)),
             "Four prespecified fit anchors differ.")
        cal=calibrate(args,base,native,util,helper,plan,bundle,budget,gate_hash,witness)
        coeff=cal["lambda_sparse"]
        hardware=runtime.pop("gpu")["selected"]
        device={k:hardware[k] for k in ("name","driver_version","memory.total","compute_cap")}
        device["fingerprint_sha256"]=util.gpu_fingerprint(hardware)
        runtime.pop("pid",None)
        identity={"execution_id":EXECUTION,"gate_sha256":gate_hash,"registered_utility_plan_sha256":PLAN,
                  "teacher_tensor_sha256":util.EXPECTED_TEACHER_CUDA,"student_initialization_sha256":util.EXPECTED_INIT,
                  "fit_tape_sha256":TAPE,"development_ownership_sha256":OWNERS,"device":device,"runtime":runtime,
                  "calibration_sha256":sha(path/"calibration.json"),"coefficient":coeff,"covered_control":coverage,
                  "utility_controls":prior}
        file=path/"identity.json"
        if file.exists():
            need(read(file)==identity,"Resume device, coefficient or checkpoint custody differs.")
        else:
            helper.write_json(file,identity)
            helper.write_json(path/"provenance.json",{"signed_inputs":inputs,"argv":[sys.executable,*sys.argv]})
        observer=module(args.amp_observer,"immutable_gmatch_amp_observer")
        trial=replace(bundle[-1]["registered_trig_r1"],relation_coefficient=coeff)
        fit=train_one(args,util,helper,base,native,observer,witness,plan,bundle,trial,ARM,budget,util.digest(identity))
        need(base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA,"Frozen teacher changed.")
        result={"status":"complete","coefficient":coeff,"calibration_wall_s":cal["elapsed_synchronized_wall_s"],
                "calibration_optimizer_updates":0,"fit":fit,"historical_control_refits":0}
    except CalibrationIneligible as error:
        result=report_ineligible(path,budget,error)
    except util.Paused as error:
        result={"status":"paused","reason":str(error)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"])
        result.update(execution_id=EXECUTION,gate_sha256=gate_hash,whole_invocation_wall_s=time.monotonic()-start,
                      finished_utc=util.utc(),pid=os.getpid())
        helper.write_json(path/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(path)}),flush=True)
    return int(result["status"]=="failed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("describe","gpu"),required=True)
    fields=("base-root","input-root","utility-root","minilm-root","efficiency-runner","validation-projection",
            "output","prior-utility-dir","prior-coverage-dir","gate","stop-file","protocol","independent-review",
            "calibration","amp-observer","fit-witness")
    for key in fields:
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve())
    parser.add_argument("--gate-sha256")
    parser.add_argument("--owner-id")
    parser.add_argument("--cpu-core",type=int,default=4)
    parser.add_argument("--segment-minutes",type=float,default=15)
    parser.set_defaults(device_policy="rtx4070-laptop")
    args=parser.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":EXECUTION,"method":METHOD,"device_policy":args.device_policy,
                          "plan_sha256":PLAN,"fit_tape_sha256":TAPE,"development_owner_sha256":OWNERS,
                          "accelerator_initialized":False},indent=2))
        return 0
    if not all(getattr(args,key.replace("-","_")) for key in fields) or not args.gate_sha256 or not args.owner_id or not 0<args.segment_minutes<=15:
        parser.error("GPU requires every approved input, independent review, unique owner and a bounded segment.")
    mini,util,helper=helpers(args)
    gate,gate_hash=gate_for(args,util,helper)
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
        stack.enter_context(util.lock(args.output/".gmatch-writer.lock"))
        latest=args.output/"latest-run-status.json"
        if latest.exists():
            status=read(latest)
            need(status["gate_sha256"]==gate_hash,"Previous segment used a different gate.")
            if status["status"] in ("complete","ineligible"):
                print("This grant already has a terminal calibration or fit receipt.")
                return 0
            need(status["status"]=="paused","Preserve the failed segment for custody review.")
        return execute(args,mini,util,helper,gate,gate_hash)


if __name__=="__main__":
    raise SystemExit(main())
