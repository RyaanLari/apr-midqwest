"""Run six fresh paired 32-update endpoints with the frozen native P8/C actor."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from early_contract import (ID,KD,L2,DOSE,TOKENS,EDGES,DEV,PAIRS,WALL,TAPE,FULL_TAPE,WITNESS,OWNERS,
                            NATIVE,INPUT,OWNER,DEVICE,NODE,LIMITS,UPSTREAM,need,sha,read,assert_roster,assert_prefix)

HERE=Path(__file__).resolve().parent
REGISTRATION="8d609642ec3e16bbeb06d3dbb04000c97b0c99ddb2a448f40a3c7a0b564774d7"
PRIOR_S=3483.299227400101
ROSTER="4d1ee54842b1627d6c900aecc04a7f60199ad1b59f6ec5715bd4f1b6cdf1f44f"
TAPE_REFERENCE="503f375bed759afab5ccd39051c54cb236bec7dc437149c6ea480c31b06f1d11"
PRIOR_UTILITY={"identity_file_sha256":"c5ab701e049391fee4b1ba1f5a09d1d66541736209f774a96181fd287e9ddd3b",
               "approved_gate_sha256":"f7751cf0f4cdfa26243314efdfdac1a40697531330c53b965658a6f9ac7bf709"}
SOURCES=("run.py","early_contract.py","fit32.py")


def frozen_sources(directory):
    need(all(sha(directory/file)==expected for file,expected in UPSTREAM.items()),"Original signed P8/C actor bytes changed.")
    sys.path.insert(0,str(directory))
    original=importlib.import_module("run_confirmation")
    for name in ("contract","fit","run_pilot","run_confirmation"):
        need(Path(sys.modules[name].__file__).resolve()==(directory/(name+".py")).resolve(),
             "Original numerical dependency imported outside the signed actor.")
    from fit32 import train_and_score
    need(train_and_score.__globals__["observe_route"] is sys.modules["fit"].observe_route,
         "The 32-update wrapper did not retain the native verified observer.")
    return original,train_and_score


def load_plan_only(args,original):
    _,mini,util,helper,actual=original.pilot.sources(args)
    need({**actual,"run_confirmation.py":sha(original.__file__)}==UPSTREAM,
         "The four executing historical source files differ.")
    need(sha(args.early_registration)==REGISTRATION,"Canonical exploratory protocol differs.")
    fresh=read(args.early_roster)
    need(sha(args.early_roster)==ROSTER and fresh["study_id"]==ID+"-v1" and fresh["native_study_id"]=="BASE-002-D1"
         and fresh["fixed_data_seed"]==209837 and fresh["stage"]=="exploratory"
         and fresh["fixed_tape_sha256"]==FULL_TAPE and fresh["prefix_tape_sha256"]==TAPE
         and fresh["development_owners_sha256"]==OWNERS and fresh["prior_roster_file_sha256"]==sha(args.roster),
         "Official independent early seed binding differs.")
    rows=assert_roster(fresh["rows"],read(args.roster))
    return rows,mini,util,helper


def authorize(args,util,source):
    gate=read(args.gate)
    expected=sha(args.gate)
    need(expected==args.gate_sha256 and gate["schema"]==ID+"-grant-v1" and gate["execution_id"]==ID
         and gate["status"]=="authorized" and gate["source_sha256"]==source
         and gate["original_actor_source_sha256"]==UPSTREAM and gate["native_commit"]==NATIVE
         and gate["input_release"]==INPUT and gate["early_registration_sha256"]==REGISTRATION
         and gate["early_roster_sha256"]==sha(args.early_roster)==ROSTER and gate["fit_prefix_sha256"]==TAPE
         and gate["early_tape_reference_sha256"]==TAPE_REFERENCE and gate["prior_utility"]==PRIOR_UTILITY
         and gate["original_full_fit_tape_sha256"]==FULL_TAPE and gate["prefix_witness_sha256"]==WITNESS
         and gate["development_ownership_sha256"]==OWNERS,
         "Positive gate, rollout source or fixed data identity differs.")
    review=read(args.independent_review)
    need(sha(args.independent_review)==gate["independent_source_review_sha256"]
         and review["execution_id"]==ID and review["decision"]=="accepted_early32_source"
         and review["source_sha256"]==source and review["early_roster_sha256"]==gate["early_roster_sha256"]
         and review["early_registration_sha256"]==REGISTRATION,"Source review is absent or differs from the signed plan.")
    owner=gate["owner"]
    need(owner["native_thread_id"]==args.owner_id==OWNER and owner["machine_node_sha256"]==util.machine_fingerprint()==NODE
         and owner["output_path_sha256"]==util.output_fingerprint(args.output) and gate["logical_cpu"]==args.cpu_core==4
         and owner["gpu"]["fingerprint_sha256"]==DEVICE and
         (owner["gpu"]["name"],owner["gpu"]["driver_version"],owner["gpu"]["memory.total"])==
            ("NVIDIA GeForce RTX 4070 Laptop GPU","610.60","8188"),
         "Wrong existing RTX owner, host or fresh output.")
    need(gate["limits"]==LIMITS and gate["hard_outer_s"]==WALL and gate["wave_outer_gpu_s"]==14400
         and gate["prior_wave_outer_gpu_s"]==PRIOR_S and gate["other_active_gpu_reservations_s"]==0
         and gate["max_invocations"]==gate["max_concurrent_gpu_owners"]==1
         and gate["paid_compute"] is False and gate["protected_lanes"] is False
         and gate["interim_development_release"] is False and gate["scoring_after_applied_step"]==DOSE,
         "Operational grant exceeds fixed dose, protected scope or exclusive physical wall.")
    return gate,expected


def run(args, original, train32, mini, util, helper, rows, source, grant, started):
    gate,gate_sha=grant
    root=args.output
    escrow=root/"escrow"
    escrow.mkdir()
    with (root/"gate.json").open("xb") as file:
        file.write(args.gate.read_bytes())
    closed=[]
    sealed=0
    budget=None
    status,phase="failed","setup"
    def event(action,**fields):
        row={"event":action,"phase":phase,"execution_id":ID,"utc":util.utc(),"pid":os.getpid(),**fields}
        util.append(root/"events.jsonl",row)
        print(json.dumps(row,allow_nan=False),flush=True)
    try:
        budget=util.Budget(root/"budget.jsonl",gate_sha,LIMITS,WALL/60,args.stop_file)
        event("native_start",locked_n=PAIRS)
        free=shutil.disk_usage(root).free
        need(free>=original.storage_floor(PAIRS),"Fresh complete 12-arm checkpoint storage is unavailable.")
        actor,custody=original.setup(args,mini,util,helper,gate,escrow)
        base,native,treatment,observer,plan,bundle,witness=actor
        prefix=assert_prefix(base.digest,bundle,witness)
        need(sum(r["owned_targets"] for r in prefix)==TOKENS and
             all(r["pair_occurrences"]==4 for r in prefix),"Registered early fitting owners or pairs differ.")
        identity={"execution_id":ID,"gate_sha256":gate_sha,"source_sha256":source,
                  "original_actor_source_sha256":UPSTREAM,"early_registration_sha256":REGISTRATION,
                  "early_roster_sha256":sha(args.early_roster),"fit_tape_sha256":TAPE,
                  "original_full_fit_tape_sha256":FULL_TAPE,"prefix_witness_sha256":WITNESS,
                  "early_tape_reference_sha256":TAPE_REFERENCE,
                  "development_ownership_sha256":OWNERS,"data_tape_donor":209837,
                  "limits":LIMITS,"storage_free_bytes_before":free,"locked_n":PAIRS,
                  "per_arm_applied":DOSE,"per_arm_fit":TOKENS,"per_arm_dev":DEV,
                  "per_treatment_edge_occurrences":EDGES,"only_studied_factor":"applied dose",
                  "prior_wave_outer_gpu_s":PRIOR_S,"argv":[sys.executable,*sys.argv],**custody}
        identity_path=root/"identity.json"
        helper.write_json(identity_path,identity)
        helper.write_json(root/"locked-roster.json",rows)
        helper.write_json(root/"fit-witness-prefix.json",prefix)
        helper.write_json(root/"fitting-prefix-ordered.json",bundle[6][:DOSE])
        helper.write_json(root/"legacy-lu1-construction-plan.json",plan)
        event("device_ready",locked_n=PAIRS)
        distinct=set()
        for row in rows:
            phase="pair"
            budget.guard()
            seed=row["master_seed"]
            pair=escrow/f"seed-{seed}"
            pair.mkdir()
            helper.write_json(pair/"started.json",row)
            event("pair_start",completed_pairs=len(closed),armed_pair_index=row["index"])
            reports={}
            for arm in row["arm_order"]:
                budget.guard()
                event("arm_start",arms_completed=sealed)
                with (pair/f"{arm}.native.log").open("x",encoding="utf8") as log, redirect_stdout(log), redirect_stderr(log):
                    reports[arm]=train32(args,util,helper,base,native if arm==KD else treatment,observer,
                                         plan,bundle,prefix,row,arm,pair,budget,sha(identity_path))
                sealed+=1
                event("arm_sealed",arms_completed=sealed,physical_attempts=budget.attempts,
                      development_targets=budget.eval_attempted)
            init=reports[KD]["initialization_sha256"]
            need(reports[L2]["initialization_sha256"]==init and init not in distinct
                 and base.model_digest(bundle[2])==custody["teacher_sha256"],
                 "Within-seed state, distinct seeds, or original frozen teacher changed.")
            distinct.add(init)
            helper.write_json(pair/"seal.json",{"seed":seed,"index":row["index"],"arm_order":row["arm_order"],
                "initialization_sha256":init,"teacher_sha256":custody["teacher_sha256"],"fit_tape_sha256":TAPE,
                "original_full_fit_tape_sha256":FULL_TAPE,"development_ownership_sha256":OWNERS,
                "paired_initial_state_sha256":sha(pair/"initial-state.json"),
                "arm_complete_sha256":{arm:sha(pair/arm/"complete.json") for arm in row["arm_order"]}})
            closed.append({"index":row["index"],"seed":seed,"seal_sha256":sha(pair/"seal.json"),
                           "physical_attempts":sum(a["physical_attempts"] for a in reports.values()),
                           "physical_training_target_presentations":sum(a["physical_training_target_presentations"] for a in reports.values()),
                           "verified_amp_skips":sum(a["verified_amp_skips"] for a in reports.values())})
            helper.write_json(escrow/"closing-index.json",closed)
            event("pair_sealed",completed_pairs=len(closed))
        phase="terminal"
        need(len(closed)==PAIRS and sealed==2*PAIRS and sum(r["physical_attempts"] for r in closed)==budget.attempts
             and budget.eval_attempted==LIMITS["max_evaluation_targets"],
             "Terminal physical and enrolled dose ledger disagrees.")
        status="complete"
    except util.Paused:
        status="paused_partial"
        (escrow/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    except Exception:
        (escrow/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    finally:
        if budget is not None:
            budget.close(status)
        result={"execution_id":ID,"status":status,"phase":phase,"pid":os.getpid(),"locked_n":PAIRS,
                "pairs_closed":len(closed),"arms_closed":sealed,"gate_sha256":gate_sha,
                "scientific_applied_updates_in_sealed_arms":sealed*DOSE,
                "scientific_fit_targets_in_sealed_arms":sealed*TOKENS,
                "physical_attempts":budget.attempts if budget else 0,"score_targets":budget.eval_attempted if budget else 0,
                "physical_fit_targets_in_sealed_pairs":sum(v["physical_training_target_presentations"] for v in closed),
                "verified_amp_skips_in_sealed_pairs":sum(v["verified_amp_skips"] for v in closed),
                "native_whole_s":time.monotonic()-started,"outcome_released":False,"source_sha256":source,
                "cohort_commitment_sha256":sha(escrow/"closing-index.json") if closed else None,"finished_utc":util.utc()}
        helper.write_json(root/"public-status.json",result)
        event("native_exit",status=status,pairs_closed=len(closed),arms_closed=sealed)
    return 0 if status=="complete" else 1


ARGS=("original-runner-dir","base-root","input-root","utility-root","minilm-root","gmatch-root",
      "efficiency-runner","validation-projection","prior-utility-dir","amp-observer","fit-witness",
      "registration","pre-pilot","roster","early-registration","early-roster","exact-route",
      "objective","route","gate","independent-review","output")


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","verify","gpu"),required=True)
    for key in (*ARGS,"stop-file"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--owner-id")
    p.add_argument("--gate-sha256")
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":ID,"paired_seeds":PAIRS,"applied_per_arm":DOSE,"fit_targets_per_arm":TOKENS,
                          "candidate_edges_per_arm":EDGES,"development_targets_per_arm":DEV,
                          "fit_prefix_sha256":TAPE,"maximum_outer_s":WALL}))
        return 0
    omitted=("prior-utility-dir","gate","independent-review","output")
    keys=ARGS if args.mode=="gpu" else tuple(k for k in ARGS if k not in omitted)
    if any(getattr(args,key.replace("-","_")) is None for key in keys):
        p.error("Required immutable source/roster/input paths are absent.")
    original,train32=frozen_sources(args.original_runner_dir)
    rows,mini,util,helper=load_plan_only(args,original)
    source={file:sha(HERE/file) for file in SOURCES}
    if args.mode=="verify":
        inputs=helper.verify_inputs(args)
        need(sha(args.validation_projection)==util.FULL,"Original published validation projection bytes differ.")
        print(json.dumps({"execution_id":ID,"verified_without_accelerator":True,"source_sha256":source,
                          "input_members":len(inputs["input_members"]),"ordered_pairs":len(rows),
                          "early_roster_sha256":sha(args.early_roster)}))
        return 0
    if not args.owner_id or not args.gate_sha256:
        p.error("The positive grant and actual physical native owner are required.")
    signed=authorize(args,util,source)
    with util.lock(args.output.parent/".eff-family-remote-gpu.lock"):
        args.output.mkdir(exist_ok=True)
        with util.lock(args.output/".early32-writer.lock"):
            need(not any((args.output/name).exists() for name in ("gate.json","budget.jsonl","escrow","public-status.json")),
                 "This one approved Job output has already been charged.")
            return run(args,original,train32,mini,util,helper,rows,source,signed,started)


if __name__=="__main__":
    raise SystemExit(main())
