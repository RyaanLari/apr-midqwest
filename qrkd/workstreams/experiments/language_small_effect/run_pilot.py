"""Run the fixed W2-SMALL-R1-P8 pilot under one signed RTX 4070 invocation."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from contract import (EXECUTION, KD, L2, DOSE, TOKENS, DEV, EDGES, PAIRS, WALL_S, TAPE, OWNERS, PLAN,
                      BASE, INPUT, OWNER, DEVICE, NODE, PRIOR, LIMITS, FROZEN, need, sha, read, load, roster_pilot)
from fit import train_and_score

HERE = Path(__file__).resolve().parent
REGISTRATION = "8544cbc4b29185978f7966b3c4d8bb6545b9dcedc8c430f7eb2f098998686fdc"
PRE_PILOT = "03ff4ce5585a92e2c4e15293354c8e133f3ce1d156d1826732c3f1636bf61490"
ROSTER = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
ROSTER_CONTENT = "fa50b06b4be86bf9bf4c20eed977b28d04570f109c01a4e82e8ecc1a2786cc18"
PRIOR_WALL = 737.7542274000589
SOURCE_FILES = ("contract.py","fit.py","run_pilot.py")
TRUSTED_REVIEWER = "01a20188-c71a-7c51-9938-ddccdca93cd0"
DEPENDENCIES = {**FROZEN,"registration":REGISTRATION,"pre_pilot":PRE_PILOT,"roster":ROSTER,
    "exact_route":"05c47c1ced890d158caa391105ce80e7223d71b85b50e4a0ed39a379a4328c8c",
    "gmatch_run":"1182378a44a95002204f2a0ae4718b94f5bb3c8ff395ba5934e14eec29da0476",
    "gmatch_fit":"d7e2acb956f3efb847a3c9880f6659b17c279aca415fab88dbc1a12789cbb7bb"}
MIN_FREE = 7 * 2**30


def sources(args):
    supplied = {name:getattr(args,name) for name in DEPENDENCIES if not name.startswith("gmatch_")}
    supplied.update(gmatch_run=args.gmatch_root/"run_gmatch.py",gmatch_fit=args.gmatch_root/"native_fit.py")
    actual = {name:sha(path) for name,path in supplied.items()}
    need(actual == DEPENDENCIES,"An immutable input, source, or prescore registration differs.")
    roster = read(args.roster)
    need((roster["study_id"],roster["fixed_tape_sha256"],roster["development_owners_sha256"],
          roster["roster_sha256"]) == (EXECUTION,TAPE,OWNERS,ROSTER_CONTENT),
         "Fixed roster construction or release identity differs.")
    sys.path.insert(0,str(args.gmatch_root))
    gmatch = load(supplied["gmatch_run"],"p8_gmatch_custody")
    mini,util,helper = gmatch.helpers(args)
    return roster_pilot(roster),mini,util,helper,{name:sha(HERE/name) for name in SOURCE_FILES}


def verify_gate(args, util, source):
    signed_sha = sha(args.gate)
    gate = read(args.gate)
    need(signed_sha == args.gate_sha256 and gate["schema"] == EXECUTION+"-grant-v1"
         and gate["execution_id"] == EXECUTION and gate["status"] == "authorized"
         and gate["registration_sha256"] == REGISTRATION and gate["pre_pilot_sha256"] == PRE_PILOT
         and gate["source_sha256"] == source and gate["roster_sha256"] == ROSTER
         and gate["native_commit"] == BASE and gate["input_release"] == INPUT
         and gate["fit_tape_sha256"] == TAPE and gate["development_ownership_sha256"] == OWNERS,
         "A positive exact-identity pilot grant is required.")
    review = read(args.independent_review)
    need(sha(args.independent_review) == gate["independent_review_sha256"]
         and review["execution_id"] == EXECUTION and review["decision"] == "accepted_small_effect_source"
         and review["reviewer_id"] == TRUSTED_REVIEWER and review["source_sha256"] == source,
         "A matching independent native source review is required.")
    owner = gate["owner"]
    need(owner["native_thread_id"] == args.owner_id == OWNER and gate["logical_cpu"] == args.cpu_core == 4
         and owner["machine_node_sha256"] == util.machine_fingerprint() == NODE
         and owner["output_path_sha256"] == util.output_fingerprint(args.output)
         and owner["gpu"]["fingerprint_sha256"] == DEVICE and gate["prior_utility"] == PRIOR
         and owner["gpu"]["name"] == "NVIDIA GeForce RTX 4070 Laptop GPU"
         and owner["gpu"]["driver_version"] == "610.60" and owner["gpu"]["memory.total"] == "8188",
         "The gate does not match this sole physical owner, device, or isolated output.")
    need(gate["limits"] == LIMITS and gate["prior_wave_outer_gpu_s"] == PRIOR_WALL
         and gate["wave_outer_gpu_s"] == 14400 and gate["max_outer_invocation_s"] == WALL_S
         and gate["max_invocations"] == 1 and gate["max_concurrent_gpu_owners"] == 1
         and gate["private_local_endpoint_escrow"] is True and gate["paid_compute"] is False
         and gate["protected_lanes"] is False and gate["public_development_results"] is False,
         "Wall, fit, score, or output disclosure grant changed.")
    return gate,signed_sha


def assert_tape(base, plan, bundle, witness):
    batches,tape = bundle[5:7]
    steps = witness["steps"]
    need(127 == len(batches) == len(tape) == len(steps) and base.digest(tape) == TAPE
         and sum(row["owned_targets"] for row in steps) == TOKENS
         and sum(row["pair_occurrences"] for row in steps) == EDGES
         and all(row["step"] == i and base.digest(raw) == row["batch_sha256"]
                 and sum(window.owned for window in batch) == row["owned_targets"]
                 for i,(raw,batch,row) in enumerate(zip(tape,batches,steps,strict=True),1))
         and plan["development"]["ownership_sha256"] == OWNERS
         and plan["development"]["owned_targets"] == DEV and len(plan["development"]["articles"]) == 28,
         "Original W2-LU1 article ownership or fixed fitting B4 tape differs.")
    return steps


def public_arm(report):
    fields = ("seed","arm","physical_attempts","scientific_updates","verified_amp_skips",
              "owned_training_targets","physical_training_target_presentations","owned_development_targets",
              "relation_occurrences","initialization_sha256","teacher_sha256","checkpoint_bytes","checkpoint_sha256",
              "fit_attempts_sha256","endpoint_sha256","setup_wall_s","fit_wall_s","evaluation_wall_s","arm_wall_s",
              "summed_synchronized_update_wall_s","max_update_allocated_bytes","max_update_reserved_bytes",
              "max_evaluation_allocated_bytes","max_evaluation_reserved_bytes")
    return {key:report[key] for key in fields}


def execute(args,gated,src,started):
    gate, gate_sha = gated
    roster,mini,util,helper,self_source = src
    root = args.output
    escrow = root/"escrow"
    escrow.mkdir()
    with (root/"gate.json").open("xb") as stream:
        stream.write(args.gate.read_bytes())
    budget,public,escrow_pairs = None,[],[]
    status = "failed"
    phase = "custody"
    def event(name,**extra):
        record={"event":name,"execution_id":EXECUTION,"utc":util.utc(),"pid":os.getpid(),**extra}
        util.append(root/"events.jsonl",record)
        print(json.dumps(record,allow_nan=False),flush=True)
    try:
        budget=util.Budget(root/"budget.jsonl",gate_sha,LIMITS,WALL_S/60,args.stop_file)
        event("native_start",signed_gate_sha256=gate_sha)
        budget.guard()
        prior = mini.verify_prior(args.prior_utility_dir,gate,util,helper)
        inputs = helper.verify_inputs(args)
        gpu = util.verify_physical_gpu(args,helper,gate)
        phase = "frozen_native_setup"
        # No setup or model routine writes directly to public stdout or stderr.
        with (escrow/"native.stdout.log").open("x",encoding="utf8") as log, redirect_stdout(log),redirect_stderr(log):
            base,_,_,_,_,native = helper.load_native(args.base_root)
            runtime = helper.bind(args,base,gpu)
            args.device = "cuda"
            plan,bundle = util.compile_plan(args,helper,base,lambda reg:base.model_inputs(
                args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),"weight",4.0)
            binder = load(args.exact_route,"p8_historical_row_l2")
            treatment,_,kernel = binder.bind(native,args.objective,args.route)
        need(util.digest(plan) == PLAN and base.model_digest(bundle[2]) == util.EXPECTED_TEACHER_CUDA
             and all(runtime[key] == value for key,value in prior["prior_runtime_numeric_fields"].items())
             and all(not p.requires_grad and p.grad is None for p in bundle[2].parameters())
             and not bundle[2].training,"Teacher, runtime, or construction identity differs.")
        witness=assert_tape(base,plan,bundle,read(args.fit_witness))
        need(shutil.disk_usage(root).free >= MIN_FREE,"Insufficient free disk for peer-local optimizer artifacts.")
        observer=load(args.amp_observer,"p8_original_amp_observer")
        hardware={key:gpu["selected"][key] for key in ("name","driver_version","memory.total","compute_cap")}
        hardware["fingerprint_sha256"]=util.gpu_fingerprint(gpu["selected"])
        runtime["gpu"]=hardware
        identity={"execution_id":EXECUTION,"gate_sha256":gate_sha,"source_sha256":self_source,
                  "dependencies":DEPENDENCIES,"input_release":inputs,"kernel":kernel,"runtime":runtime,
                  "teacher_sha256":util.EXPECTED_TEACHER_CUDA,"fit_tape_sha256":TAPE,
                  "fitting_tape_donor":209837,"development_ownership_sha256":OWNERS,
                  "prior_utility":prior,"legacy_lu1_helper_plan_sha256":PLAN,"roster_sha256":ROSTER,
                  "prior_wave_outer_gpu_s":PRIOR_WALL,"pid":os.getpid()}
        identity_file = root/"identity.json"
        helper.write_json(identity_file,identity)
        helper.write_json(root/"legacy-lu1-construction-plan.json",plan)
        helper.write_json(root/"registered-pilot-plan.json",{
            "execution_id":EXECUTION,"ordered_pilot":roster,"shared_fit_tape_sha256":TAPE,
            "training_targets_per_arm":TOKENS,"development_ownership_sha256":OWNERS,
            "development_articles":plan["development"]["articles"],"development_targets_per_arm":DEV,
            "applied_updates_per_arm":DOSE,"condition":{"arms":{
                KD:{**asdict(bundle[-1]["ordinary_kd"]),"seed":"roster master for cold init and dropout"},
                L2:{**asdict(bundle[-1]["registered_trig_r1"]),"seed":"roster master for cold init and dropout",
                    "feature_transform":"frozen 32-bin means followed by row-L2 normalization"}}},
            "checkpoint_retention":"peer-local","publish_endpoints":False})
        shutil.copyfile(args.fit_witness,root/"fit-witness.json")
        event("device_ready",fitting_tape_sha256=TAPE,development_ownership_sha256=OWNERS,
              setup_wall_s=time.monotonic()-started,hardware=hardware)
        distinct=set()
        for row in roster:
            phase="pair_execution"
            budget.guard()
            seed=row["master_seed"]
            pair=escrow/f"seed-{seed}"
            pair.mkdir()
            event("pair_start",seed=seed,pair_index=row["index"],arm_order=row["arm_order"])
            reports={}
            for arm in row["arm_order"]:
                actor = native if arm==KD else treatment
                event("arm_start",seed=seed,arm=arm)
                with (pair/f"{arm}.native.log").open("x",encoding="utf8") as log, redirect_stdout(log),redirect_stderr(log):
                    report=train_and_score(args,util,helper,base,actor,observer,plan,bundle,witness,row,arm,pair,
                                           budget,sha(identity_file))
                reports[arm]=report
                live=public_arm(report)
                public.append(live)
                event("arm_sealed",**live,total_physical_attempts=budget.attempts,total_dev_targets=budget.eval_attempted)
            init=reports[KD]["initialization_sha256"]
            need(init == reports[L2]["initialization_sha256"] and init not in distinct
                 and base.model_digest(bundle[2]) == util.EXPECTED_TEACHER_CUDA,
                 "Initializations not paired/independent, or teacher changed.")
            distinct.add(init)
            seal={"seed":seed,"index":row["index"],"arm_order":row["arm_order"],
                  "initialization_sha256":init,"teacher_sha256":util.EXPECTED_TEACHER_CUDA,
                  "fit_tape_sha256":TAPE,"development_ownership_sha256":OWNERS,
                  "arm_complete_sha256":{arm:sha(pair/arm/"complete.json") for arm in row["arm_order"]},
                  "paired_initial_state_sha256":sha(pair/"initial-state.json")}
            helper.write_json(pair/"seal.json",seal)
            escrow_pairs.append({"seed":seed,"seal_sha256":sha(pair/"seal.json")})
            event("pair_sealed",**escrow_pairs[-1],pairs_completed=len(escrow_pairs))
        phase="terminal_meter"
        need(len(escrow_pairs) == PAIRS and len(public) == PAIRS*2 and
             sum(row["physical_attempts"] for row in public) == budget.attempts and budget.eval_attempted == PAIRS*2*DEV,
             "The completed study ledger differs from the per-arm receipts.")
        status="complete"
    except util.Paused:
        status="paused_partial"
        (escrow/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    except Exception:
        (escrow/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    finally:
        if budget is not None:
            budget.close(status)
        result={"execution_id":EXECUTION,"status":status,"phase":phase,"pid":os.getpid(),"gate_sha256":gate_sha,
                "pairs_completed":len(escrow_pairs),"arms_completed":len(public),"pairs":escrow_pairs,
                "physical_attempts_precharged":budget.attempts if budget else 0,
                "development_targets_precharged":budget.eval_attempted if budget else 0,
                "sealed_arms":public,"native_invocation_wall_s":time.monotonic()-started,
                "source_sha256":self_source,"development_values_released":False,"finished_utc":util.utc()}
        helper.write_json(root/"public-status.json",result)
        event("native_exit",status=status,pairs_completed=len(escrow_pairs),arms_completed=len(public),
              native_invocation_wall_s=result["native_invocation_wall_s"])
    return 0 if status=="complete" else 1


PATHS=("base-root","input-root","utility-root","minilm-root","gmatch-root","efficiency-runner",
       "validation-projection","prior-utility-dir","amp-observer","fit-witness","registration",
       "pre-pilot","roster","exact-route","objective","route","gate","independent-review","output")


def main():
    start=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","verify","gpu"),required=True)
    for key in (*PATHS,"stop-file"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--owner-id")
    p.add_argument("--gate-sha256")
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":EXECUTION,"pairs":PAIRS,"arms":{KD:0,L2:.025},"updates_per_arm":DOSE,
                          "fit_targets":TOKENS,"development_targets":DEV,"gpu_initialized":False,
                          "roster_sha256":ROSTER,"outer_wall_cap_s":WALL_S}))
        return 0
    required = PATHS if args.mode=="gpu" else tuple(key for key in PATHS if key not in (
        "gate","independent-review","output","prior-utility-dir"))
    if any(getattr(args,key.replace("-","_")) is None for key in required):
        p.error("Missing required source or input paths for this mode.")
    src=sources(args)
    _,_,util,helper,source=src
    if args.mode=="verify":
        verified=helper.verify_inputs(args)
        print(json.dumps({"status":"verified_input_bytes_no_accelerator","source_sha256":source,
                          "input_member_count":len(verified["input_members"]),"ordered_pilot_pairs":len(src[0])}))
        return 0
    if not args.gate_sha256 or not args.owner_id:
        p.error("A positive pilot grant and native owner are required.")
    gate=verify_gate(args,util,source)
    with util.lock(args.output.parent/".eff-family-remote-gpu.lock"):
        args.output.mkdir(exist_ok=True)
        with util.lock(args.output/".pilot-writer.lock"):
            need(not any((args.output/key).exists() for key in ("gate.json","budget.jsonl","public-status.json","escrow")),
                 "Pilot output is already in custody. This grant explicitly authorizes a single invocation.")
            return execute(args,gate,src,start)


if __name__=="__main__":
    raise SystemExit(main())
