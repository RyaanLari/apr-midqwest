"""Calibrate and, only if eligible, fit one immutable native sparse row-L2 arm."""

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

from route import native_with_row_l2, need

EXECUTION = "W2-L2-R1"
ARM = "row_l2_sparse_r1"
METHOD = "native-sparse-trig-r1-row-l2-32-bins-only"
COEFFICIENT = .025
BAND = (.01,.10)
PRIOR_GMATCH_SHA = "3be47bdd8dd123aa58161ae98c46c67db840d979c469391f5aa6d43585ea3f3e"
PRIOR_REVIEW_SHA = "eae69711af24f6aa6f6afd196c50e2b17f9246f6a1dffa7878955b65724232f8"
PLAN = "54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
GMATCH = {"run_gmatch.py":"1182378a44a95002204f2a0ae4718b94f5bb3c8ff395ba5934e14eec29da0476",
          "native_fit.py":"d7e2acb956f3efb847a3c9880f6659b17c279aca415fab88dbc1a12789cbb7bb"}
FROZEN = {"objective.py":"73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f",
          "probe.py":"c8bddc974d85c8029151afceff6b0fdcc4e4d75eb05e75b3d6b50eaf36e1aab8",
          "geometry.py":"92ca32824768244d2860e6af52c583d344449c4b1c2e367518f5d3eb6d05e56f",
          "classical_protocol":"9ddf69ec50d6d82450d8c2e570b52887ba1534d81f04e3697d593810b72b8477",
          "coordinator_protocol":"52312ffb45d9b2c2432cd893dc17f1ad75e65a731656841cae969261454d88af"}
HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec)
    sys.modules[name]=loaded
    spec.loader.exec_module(loaded)
    return loaded


def dependencies(args):
    paths={"objective.py":args.classical_root/"objective.py","probe.py":args.classical_root/"probe.py",
           "geometry.py":args.gradient_geometry,"classical_protocol":args.classical_protocol,
           "coordinator_protocol":args.coordinator_protocol}
    for name,path in paths.items():
        need(sha(path)==FROZEN[name],f"Frozen row-L2 dependency differs: {name}")
    for name,value in GMATCH.items():
        need(sha(args.gmatch_root/name)==value,f"Frozen custody or native-fit helper differs: {name}")
    sys.path.insert(0,str(args.gmatch_root))
    gmatch=module(args.gmatch_root/"run_gmatch.py","row_l2_gmatch_custody")
    import native_fit
    need(Path(native_fit.__file__).resolve()==args.gmatch_root/"native_fit.py",
         "Wrong immutable native fit import.")
    mini,util,helper=gmatch.helpers(args)
    return gmatch,native_fit,mini,util,helper


def load_classical(args):
    # Delay the objective's Torch import until CUDA visibility and identity are fixed.
    need("objective" not in sys.modules,"Objective import already occupied.")
    objective=module(args.classical_root/"objective.py","objective")
    probe=module(args.classical_root/"probe.py","row_l2_registered_probe")
    need(sys.modules["objective"] is objective and callable(probe.calibrate_loaded),
         "The probe must use the exact fit objective and loaded API.")
    geometry=module(args.gradient_geometry,"row_l2_registered_geometry")
    return objective,probe,geometry


def check_signal(value,witness,device):
    need(value["seed"]==209837 and value["fit_tape_sha256"]==TAPE and
         value["model_updates"]==value["development_scores"]==0 and
         (value["device"]=="cpu" if device=="cpu" else value["device"]=="cuda:0"),
         "Row-L2 calibration seed, actor, accelerator or update scope differs.")
    anchors=value["anchors"]
    expected=witness[:4]
    need(len(anchors)==len(expected)==4 and [a["anchor_index"] for a in anchors]==list(range(4))
         and [a["roster_sha256"] for a in anchors]==[r["batch_sha256"] for r in expected]
         and [a["owned_targets"] for a in anchors]==[r["owned_targets"] for r in expected],
         "Calibration anchor identity or ordered owned targets differs.")
    ratios=[]
    for anchor in anchors:
        vals=(anchor["ordinary_l2"],anchor["native_weighted_l2"],anchor["row_l2_weighted_l2"])
        need(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in vals) and
             anchor["identity_verified"] is True and anchor["scalars_finite"] is True,
             "Calibration lacks a finite positive parameter-gradient norm or failed its identity checks.")
        ratios.append(vals[2]/vals[0])
    need(all(math.isfinite(r) and r>0 for r in ratios),"A parameter-gradient norm ratio is invalid.")
    middle=statistics.median(ratios)
    decision=value["decision"]
    inside=BAND[0]<=middle<=BAND[1]
    need(decision["fixed_coefficient"]==COEFFICIENT and (decision["lower"],decision["upper"])==BAND
         and all(math.isclose(a,b,rel_tol=1e-12) for a,b in
                 zip(ratios,decision["four_row_l2_to_base_ratios"],strict=True))
         and math.isclose(middle,decision["median_row_l2_to_base"],rel_tol=1e-12)
         and decision["inside_registered_band"] is inside,
         "The computed median strength and calibration disposition disagree.")
    return middle,inside


def authorize(args,util,helper,witness):
    gate=read(args.gate)
    gate_hash=sha(args.gate)
    need(gate_hash==args.gate_sha256 and gate["schema"]=="W2-L2-R1-gate-v1"
         and gate["status"]=="authorized" and gate["execution_id"]==EXECUTION and gate["method"]==METHOD
         and gate["fixed_coefficient"]==COEFFICIENT and tuple(gate["strength_band"])==BAND
         and gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT
         and gate["registered_utility_plan_sha256"]==PLAN and gate["fit_tape_sha256"]==TAPE
         and gate["development_ownership_sha256"]==OWNERS and gate["paid_compute"] is False
         and gate["protected_lanes"] is False and gate["conditional_fit_authorized"] is True,
         "Separate released coordinator grant required before operating a device.")
    source={"run_l2.py":sha(__file__),"route.py":sha(HERE/"route.py"),
            **FROZEN,**GMATCH}
    need(gate["source_sha256"]==source,"Resolved references differ from signed row-L2 source.")
    proof=gate["independent_review"]
    receipt=read(args.independent_review)
    need(sha(args.independent_review)==proof["file_sha256"] and proof["reviewer"] and proof["commit"]
         and receipt["decision"]=="accepted_row_l2_source" and receipt["source_sha256"]==source,
         "Exact independent source review required.")
    cpu_proof=gate["cpu_eligibility"]
    cpu=read(args.cpu_receipt)
    cpu_input=read(args.cpu_input_receipt)
    need(sha(args.cpu_receipt)==cpu_proof["calibration_sha256"] and
         sha(args.cpu_input_receipt)==cpu_proof["input_sha256"] and cpu_proof["independent_review_ref"]
         and cpu_input["objective_lf_sha256"]==FROZEN["objective.py"] and cpu_input["probe_lf_sha256"]==FROZEN["probe.py"]
         and cpu["initialization_sha256"]==util.EXPECTED_INIT and cpu["teacher_dtype"]=="torch.float32"
         and cpu["teacher_tensor_sha256"]=="60cf43970898870a23f76aaf30123b578c8deb012f8ba74cab5848eabdb080f2"
         and cpu["isolated_numerical_scale"]==1, "CPU proof is not bound to the immutable fit-only actor.")
    cpu_median,cpu_ok=check_signal(cpu,witness["steps"],"cpu")
    need(cpu_ok,"The independent CPU signal is outside [.01,.10]; no GPU invocation is eligible.")
    owner=gate["owner"]
    env=os.environ.get("CODEX_THREAD_ID")
    need(owner["native_thread_id"]==args.owner_id and (not env or env==args.owner_id) and
         owner["machine_node_sha256"]==util.machine_fingerprint()
         and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU"
         and gate["approved_output_path_sha256"]==util.output_fingerprint(args.output)
         and gate["logical_cpu"]==args.cpu_core==4 and gate["owner_custody_ref"]
         and args.output.name==EXECUTION, "Same one-owner native RTX 4070 path required.")
    prior_device=read(args.gmatch_terminal)
    prior_review=read(args.gmatch_terminal_review)
    need(sha(args.gmatch_terminal)==gate["prior_gmatch_terminal_sha256"]==PRIOR_GMATCH_SHA
         and prior_device["packet"]=="W2-GMATCH-R1" and prior_device["status"]=="ineligible"
         and prior_device["physical_fit_attempts"]==prior_device["scored_targets"]==0
         and prior_device["physical_anchor_count"]==4
         and sha(args.gmatch_terminal_review)==gate["prior_gmatch_review_sha256"]==PRIOR_REVIEW_SHA
         and prior_review["decision"]=="accepted_calibration_only_ineligible"
         and prior_review["native_return"]=="a40d2012b9058275772f4fb4d66dfba921d568ae",
         "The previous matched-method device segment has not been authentically closed.")
    lim=gate["limits"]
    fields=("max_utility_wall_s","reserve_drain_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s")
    need(lim["max_utility_updates"]==131 and lim["max_applied_updates"]==127 and lim["max_amp_skips"]==4
         and lim["max_evaluation_targets"]==118080 and lim["max_calibration_anchors"]==4
         and all(type(lim[k]) in (int,float) and math.isfinite(lim[k]) and lim[k]>=0 for k in fields)
         and 30<=lim["reserve_drain_s"]<lim["max_utility_wall_s"]<=900
         and prior_device["updated_wave_gpu_s"]<=lim["initial_pilot_prior_gpu_s"]<=lim["campaign_prior_gpu_s"]
         and lim["initial_pilot_prior_gpu_s"]+lim["max_utility_wall_s"]<=3600
         and lim["campaign_prior_gpu_s"]+lim["max_utility_wall_s"]<=14400,
         "Cumulative device, update or score capacity differs.")
    return gate,gate_hash,cpu_median


def calibrate_device(args,gmatch,util,helper,probe,geometry,base,native,actors,reg,batches,tape,witness,budget,gate_hash):
    path=args.output/"calibration.json"
    started=args.output/"calibration.started.json"
    teacher,_,_,cfg,device=actors
    need(all(base.digest(rows)==want["batch_sha256"] for rows,want in
             zip(tape[:4],witness["steps"][:4],strict=True)),"Native fit prefix differs.")
    if path.exists():
        value=read(path)
        need(value["gate_sha256"]==gate_hash and value["compiled_plan_sha256"]==PLAN and
             value["teacher_tensor_sha256"]==util.EXPECTED_TEACHER_CUDA and
             value["initialization_sha256"]==util.EXPECTED_INIT,"Sealed device calibration belongs to another run.")
        return value
    budget.guard()
    need(not started.exists(),"Incomplete calibration has already consumed the four-anchor lease.")
    helper.write_json(started,{"anchor_cap":4,"gate_sha256":gate_hash,"started_utc":util.utc()})
    torch=base.torch
    student=base.initialized_student(reg["study_id"],209837,cfg,device).train()
    model_sha=base.model_digest(student)
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state(device)
    logged=[]
    def log_anchor(row):
        need(len(logged)<4,"Extra calibration anchor.")
        logged.append(row)
        util.append(args.output/"calibration-anchors.jsonl",row)
    begin=time.perf_counter()
    value=probe.calibrate_loaded(geometry,base,native,teacher,student,batches,reg["native_training"]["language"],
                                 reg["losses"],cfg.eos_token_id,guard=budget.guard,on_anchor=log_anchor)
    torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-begin
    need(model_sha==base.model_digest(student)==util.EXPECTED_INIT
         and base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA
         and all(p.grad is None for m in (student,teacher) for p in m.parameters())
         and torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state(device))
         and len(logged)==4 and gmatch.canonical_rows(logged)==gmatch.canonical_rows(value["anchors"]),
         "Native calibration altered state or omitted an anchor.")
    value.update(gate_sha256=gate_hash,compiled_plan_sha256=PLAN,wall_s_synchronized=elapsed,
                 physical_fit_only_target_presentations=sum(r["owned_targets"] for r in logged))
    helper.write_json(path,value)
    return value


def no_fit_result(path,budget,median_value,calibration):
    need(budget.attempts==budget.eval_attempted==0 and not (path/ARM).exists()
         and len(calibration["anchors"])==4,"Ineligible calibration must have zero fit and scorer charges.")
    return {"status":"ineligible","coefficient":COEFFICIENT,"gpu_median_ratio":median_value,
            "registered_band":BAND,"calibration_sha256":sha(path/"calibration.json"),
            "calibration_anchors":4,"calibration_wall_s":calibration["wall_s_synchronized"],
            "calibration_fit_target_presentations":calibration["physical_fit_only_target_presentations"],
            "physical_fit_attempts":0,"applied_updates":0,"development_targets":0}


def execute(args,deps,gate,gate_hash,cpu_median,witness):
    gmatch,native_fit,mini,util,helper=deps
    start=time.monotonic()
    path=args.output
    permit=path/"gate.json"
    if not permit.exists():
        with permit.open("xb") as out:
            out.write(args.gate.read_bytes())
    need(sha(permit)==gate_hash,"Another grant already controls the output.")
    budget=None
    result={"status":"failed"}
    try:
        budget=util.Budget(path/"budget.jsonl",gate_hash,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        prior=mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        need(gate["limits"]["initial_pilot_prior_gpu_s"]>=prior["charged_native_wall_s"],
             "Prior work is missing from the allocation.")
        inputs=helper.verify_inputs(args)
        selected=util.verify_physical_gpu(args,helper,gate)
        base,_,_,_,_,native=helper.load_native(args.base_root)
        runtime=helper.bind(args,base,selected)
        obj,probe,geometry=load_classical(args)
        args.device="cuda"
        reg=util.read(args.base_root/"configs/experiments/base002_registration.json")
        actors=base.model_inputs(args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg)
        teacher,tokenizer,_,cfg,_=actors
        tokens,_,_=base.load_lane(args.input_root/helper.LEDGER,"train",tokenizer,vocab=cfg.vocab_size)
        batches,tape,_=util.training_tape(tokens,reg,127)
        need(base.digest(tape)==TAPE and sum(w.owned for batch in batches for w in batch)==32976
             and all(runtime[k]==v for k,v in prior["prior_runtime_numeric_fields"].items())
             and base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA,
             "The live fit tape, matched teacher or precision differs.")
        hw=runtime.pop("gpu")["selected"]
        actual={k:hw[k] for k in ("name","driver_version","memory.total","compute_cap")}
        actual["fingerprint_sha256"]=util.gpu_fingerprint(hw)
        runtime.pop("pid",None)
        if not (path/"provenance.json").exists():
            helper.write_json(path/"provenance.json",{"gate_sha256":gate_hash,"signed_inputs":inputs,
                "argv":[sys.executable,*sys.argv],"actual_device":actual,"actual_runtime":runtime})
        cal=calibrate_device(args,gmatch,util,helper,probe,geometry,base,native,actors,reg,batches,tape,witness,budget,gate_hash)
        gpu_median,passed=check_signal(cal,witness["steps"],"cuda")
        if not passed:
            result=no_fit_result(path,budget,gpu_median,cal)
        else:
            budget.guard()
            plan,bundle=util.compile_plan(args,helper,base,lambda cfg:actors,"weight",4.)
            need(util.digest(plan)==PLAN and plan["seed"]==209837 and bundle[6]==tape
                 and plan["development"]["ownership_sha256"]==OWNERS,"Compiled fit or scorer identities differ.")
            identity={"execution_id":EXECUTION,"gate_sha256":gate_hash,"actual_device":actual,"runtime":runtime,
                "plan_sha256":PLAN,"fit_tape_sha256":TAPE,"ownership_sha256":OWNERS,"coefficient":COEFFICIENT,
                "cpu_calibration_sha256":gate["cpu_eligibility"]["calibration_sha256"],
                "gpu_calibration_sha256":sha(path/"calibration.json"),"cpu_median_ratio":cpu_median,
                "gpu_median_ratio":gpu_median,"teacher_sha256":util.EXPECTED_TEACHER_CUDA,
                "student_initialization_sha256":util.EXPECTED_INIT,"prior_utility":prior}
            file=path/"identity.json"
            if file.exists():
                need(read(file)==identity,"Resume changed teacher, device, calibration or prior custody.")
            else:
                helper.write_json(file,identity)
            observer=gmatch.module(args.amp_observer,"row_l2_frozen_amp_observer")
            trial=bundle[-1]["registered_trig_r1"]
            fit=native_fit.train_one(args,util,helper,base,native_with_row_l2(native,obj),observer,witness,
                                     plan,bundle,trial,ARM,budget,util.digest(identity))
            need(base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA,"The fixed teacher changed.")
            result={"status":"complete","coefficient":COEFFICIENT,"cpu_median_ratio":cpu_median,
                    "gpu_median_ratio":gpu_median,"fit":fit,"calibration_anchors":4,
                    "calibration_fit_target_presentations":cal["physical_fit_only_target_presentations"],
                    "calibration_wall_s":cal["wall_s_synchronized"],"historical_control_refits":0}
    except util.Paused as reason:
        result={"status":"paused","reason":str(reason)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"])
        result.update(execution_id=EXECUTION,gate_sha256=gate_hash,finished_utc=util.utc(),pid=os.getpid(),
                      whole_invocation_wall_s=time.monotonic()-start)
        helper.write_json(path/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(path)}),flush=True)
    return int(result["status"]=="failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","gpu"),required=True)
    keys=("base-root","input-root","utility-root","minilm-root","efficiency-runner","validation-projection",
          "output","prior-utility-dir","gmatch-root","gradient-geometry","classical-root","classical-protocol",
          "coordinator-protocol","gate","stop-file","cpu-receipt","cpu-input-receipt","independent-review",
          "gmatch-terminal","gmatch-terminal-review",
          "amp-observer","fit-witness")
    for key in keys:
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--gate-sha256")
    p.add_argument("--owner-id")
    p.add_argument("--cpu-core",type=int,default=4)
    p.add_argument("--segment-minutes",type=float,default=15)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":EXECUTION,"method":METHOD,"coefficient":COEFFICIENT,
                          "band":BAND,"fit_tape_sha256":TAPE,"development_ownership_sha256":OWNERS,
                          "accelerator_initialized":False}))
        return 0
    if not all(getattr(args,k.replace("-","_")) for k in keys) or not args.gate_sha256 or not args.owner_id or not 0<args.segment_minutes<=15:
        p.error("A positive bounded owner/source grant and a sealed passing CPU calibration are required.")
    deps=dependencies(args)
    _,_,_,util,helper=deps
    witness=read(args.fit_witness)
    gate,gate_hash,median_cpu=authorize(args,util,helper,witness)
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
        stack.enter_context(util.lock(args.output/".row-l2-writer.lock"))
        file=args.output/"latest-run-status.json"
        if file.exists():
            saved=read(file)
            need(saved["gate_sha256"]==gate_hash,"Another grant owns the prior status.")
            if saved["status"] in ("complete","ineligible"):
                print("The one-arm execution has a terminal receipt.")
                return 0
            raise ValueError("This registration grants one invocation; preserve the partial and return.")
        need(not (args.output/"budget.jsonl").exists(),"An earlier invocation was already charged.")
        return execute(args,deps,gate,gate_hash,median_cpu,witness)


if __name__=="__main__":
    raise SystemExit(main())
