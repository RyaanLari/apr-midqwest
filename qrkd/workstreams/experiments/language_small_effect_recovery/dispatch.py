"""Resume only the authenticated final W2-SMALL-R1-C pair after its administrative stop."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from scope import classify, check, GATE, LOCK, KD, CAND, DEV, FIT, TAPE
from recover import read, recover_one, sha, copy_exact

HERE=Path(__file__).resolve().parent
ID="W2-SMALL-R1-C-R2"
SOURCE_NAMES=("dispatch.py","scope.py","recover.py","union.py")
ORIGINAL={"contract.py":"96f5ad40cd1740deb31ea66de951022c4ced24ebad568291f8665c756b29382a",
          "fit.py":"06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
          "run_pilot.py":"782ef55b079e773400dc44ddbe5d6ccb30907a54d7b323ce5936f7486cf018bc",
          "run_confirmation.py":"5e0450a24f95edca3a7e3c5a15537d6e55e8afaa69041234df776f17d9dcdc56"}
FIRST_TERMINAL="2f97de5e62db2c0104ec588208ce5888bafaa0df21cb7a1f3fe06fd47e86b4dc"
MASK="ad742b0d1f88da9a2b0a38c5e204421b1207cfc535b85d6769faccc718812e35"
OLD_BUDGET="a327693af20b6b03ceddcbef7947f6a381cc43682db37064bbb81c97f17fa03f"
OLD_IDENTITY="71d00717e4ed4cb90434789262dd36f948bb71323b4bccc03233937ba89d66eb"
OLD_OUTER="1c55f26cc821f8e7fe624524046c96e2cc9d1ad6f5f24fd1b96cc0501d6a0ee0"
CHECKPOINT="731d5d940d8e43afc056effd2b80bccbf4dad98d73780e9105215a6713463541"
TRACE="3c9058e941c079186155a9042a811409614a8ab064c564a66339e5b27ce3033b"
OWNER="01a20287-35e1-74b0-afc2-4147f67919b6"
OUTPUT="412315d1a1c0a1333a9f974c498303d4c9c202e19926b1f10b05bc89067ae70a"
MACHINE="5770026f4318a6c4f0fdcce691fff65a89f1a40b60a89e996c824c5507f2be00"
DEVICE="e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
TEACHER="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
OWNERS="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
SEED=176950108
CONTINUED=31
PREFIX_OWNERS=8109
NEW_UPDATES=223
NEW_OWNERS=57843
NEW_DEV=236160
OLD_WALL=1623.170999999973
PRIOR_WAVE=3299.3932274000254
WALL=300
DRAIN=20


def sources():
    return {name:sha(HERE/name) for name in SOURCE_NAMES}


def checked_source(directory):
    check(all(sha(directory/name)==h for name,h in ORIGINAL.items()),"Original scientific source mismatch.")
    sys.path.insert(0,str(directory))
    native=importlib.import_module("run_confirmation")
    fit=importlib.import_module("fit")
    for name in ("contract","fit","run_pilot","run_confirmation"):
        check(Path(sys.modules[name].__file__).resolve()==(directory/(name+".py")).resolve(),
              "Wrong imported locked actor.")
    return native,fit


def check_public(receipt,terminal):
    counts=receipt["original_counts"]
    job=receipt["original_job"]
    check(receipt["status"]=="censored_original_job_verified" and receipt["packet"]=="W2-SMALL-R1-C"
          and receipt["original_tree_custody"]["source_and_copy_byte_hashes_verified"] is True
          and job["original_budget_sha256"]==OLD_BUDGET and job["original_outer_sha256"]==OLD_OUTER
          and job["outer_wall_s"]==terminal["elapsed_process_s"]==OLD_WALL
          and terminal["status"]=="incomplete" and terminal["exit_code"]==1 and terminal["job_active_processes_at_exit"]==0
          and job["native_status"]=="paused_partial" and job["hard_timeout"] is False
          and job["zero_live_job_processes"] is True and job["total_wave_charge_s"]==PRIOR_WAVE
          and job["reason"]=="native Budget.guard raised Paused before the next precharge",
          "Original Job did not close at the authenticated administrative boundary.")
    check((counts["sealed_pairs"],counts["sealed_arms"],counts["applied_scientific_steps"],
           counts["physical_fit_precharges"],counts["owned_fit_targets"],counts["charged_score_targets"])==
          (10,20,2571,2571,667629,2361600) and counts["verified_amp_skips"]==0
          and (receipt["remaining_distinct_fit_updates"],receipt["remaining_distinct_fit_targets"],
               receipt["remaining_distinct_dev_targets"])==(NEW_UPDATES,NEW_OWNERS,NEW_DEV),
          "Original and remaining resource identities changed.")
    first,second=receipt["missing_cell_modes"]
    check(first["mode"]=="resume_original_partial_checkpoint" and first["arm_ordinal_in_final_pair"]==1
          and first["checkpoint_identity_and_prefix_matched"] is True
          and first["checkpoint_bound_run_identity_sha256"]==OLD_IDENTITY
          and first["original_checkpoint_sha256"]==CHECKPOINT and first["original_fit_journal_sha256"]==TRACE
          and first["durable_applied_steps"]==first["durable_physical_attempts"]==CONTINUED
          and first["durable_owned_fit_targets"]==PREFIX_OWNERS and first["verified_amp_skips"]==0
          and first["unclosed_fit_precharges"]==first["uncheckpointed_journal_attempts"]==first["score_precharges"]==0
          and first["remaining_distinct_fit_steps"]==96 and first["remaining_distinct_fit_targets"]==24867,
          "An exact first-arm fit checkpoint must close 31 unique updates without a dangling charge.")
    check(second["arm_ordinal_in_final_pair"]==2 and second["mode"]=="original_cold_initialization"
          and second["never_started"] is True and second["checkpoint_present"] is False
          and second["fit_journal_present"] is False and second["fit_precharges"]==second["score_precharges"]==0
          and second["remaining_distinct_fit_steps"]==127 and second["remaining_distinct_fit_targets"]==32976,
          "The second missing arm is not an untouched cold slot.")


def authorize(args,gate,rows,util):
    got=sha(args.recovery_grant)
    check(got==args.recovery_grant_sha256 and gate["status"]=="authorized" and gate["schema"]==ID+"-grant-v1"
          and gate["execution_id"]==ID and gate["original_terminal_sha256"]==FIRST_TERMINAL
          and gate["original_gate_sha256"]==GATE and gate["decision_lock_sha256"]==LOCK
          and gate["administrative_stop_verified"] is True and gate["recovery_source_sha256"]==sources()
          and sha(args.masked_inventory)==gate["masked_inventory_sha256"]==MASK
          and sha(args.original_terminal)==FIRST_TERMINAL and sha(args.original_outer)==OLD_OUTER
          and gate["original_outer_sha256"]==OLD_OUTER,"Exact prior, source or new grant binding differs.")
    review=read(args.recovery_review)
    check(sha(args.recovery_review)==gate["independent_source_review_sha256"]
          and review["execution_id"]==ID and review["decision"]=="accepted_confirmation_continuation_source"
          and review["source_sha256"]==sources(),"Independent continuation source review differs.")
    check(gate["owner_id"]==args.owner_id==OWNER and gate["logical_cpu"]==args.cpu_core==4
          and gate["machine_node_sha256"]==util.machine_fingerprint()==MACHINE
          and gate["output_path_sha256"]==util.output_fingerprint(args.recovery_output)==OUTPUT
          and gate["gpu_fingerprint_sha256"]==DEVICE and gate["max_invocations"]==gate["max_concurrent_gpu_owners"]==1
          and gate["prior_physical_wave_s"]==PRIOR_WAVE and gate["hard_outer_s"]==WALL
          and gate["paid_compute"] is False and gate["protected_lanes"] is False,"Wrong fresh output, machine, GPU or resources.")
    check(len(rows)==11 and rows[-1]["master_seed"]==SEED and rows[-1]["arm_order"]==[KD,CAND]
          and gate["missing_slots"]==[[SEED,KD],[SEED,CAND]],"Wrong final fixed seed/order.")
    check(gate["limits"]=={"max_utility_wall_s":WALL,"reserve_drain_s":DRAIN,
                            "max_utility_updates":NEW_UPDATES,"max_evaluation_targets":NEW_DEV}
          and gate["remaining_distinct_fit_updates"]==NEW_UPDATES
          and gate["remaining_distinct_fit_targets"]==NEW_OWNERS
          and gate["prefix_replay_authorized"] is False,"Recovery dose changed or physical repeat was enabled.")
    check(not args.recovery_output.exists() and args.recovery_output.parent==args.output.parent
          and args.recovery_output.resolve()!=args.output.resolve(),"Fresh isolated sibling directory required.")
    meta=read(args.original_outer)
    check(meta["native_pid"]==read(args.original_terminal)["native_pid"] and meta["exit_code"]==1
          and meta["job_active_processes_at_exit"]==0 and not meta["hard_timeout"]
          and meta["elapsed_process_s"]==OLD_WALL,"Original OS terminal disagrees.")
    return got


def derive_inventory(root,gate,rows):
    check(sha(root/"identity.json")==gate["original_identity_sha256"]==OLD_IDENTITY
          and sha(root/"budget.jsonl")==gate["original_budget_sha256"]==OLD_BUDGET,
          "Original optimizer identity or journal changed.")
    st=root/"public-status.json"
    index=root/"escrow"/"closing-index.json"
    check(sha(st)==gate["original_public_status_sha256"] and sha(index)==gate["original_closing_index_sha256"],
          "Original sealed arm set changed.")
    status=read(st)
    sealed=read(index)
    check(status["status"]=="paused_partial" and status["pairs_closed"]==10 and status["arms_closed"]==20 and len(sealed)==10,
          "Original completed identities or stop status differs.")
    inventory=[]
    for prior,row in zip(sealed,rows[:10],strict=True):
        seed=row["master_seed"]
        pair=root/"escrow"/f"seed-{seed}"
        check(prior["seed"]==seed and prior["index"]==row["index"] and sha(pair/"seal.json")==prior["seal_sha256"],
              "Original pair order or seal differs.")
        seal=read(pair/"seal.json")
        check(seal["teacher_sha256"]==TEACHER and seal["fit_tape_sha256"]==TAPE
              and seal["development_ownership_sha256"]==OWNERS and seal["arm_order"]==row["arm_order"],
              "Original sealed teacher, tape, owner identity or counterbalancing changed.")
        for arm in row["arm_order"]:
            arm_path=pair/arm/"complete.json"
            check(sha(arm_path)==seal["arm_complete_sha256"][arm],"Original arm receipt changed.")
            a=read(arm_path)
            check((a["seed"],a["arm"],a["scientific_updates"],a["physical_attempts"],a["verified_amp_skips"],
                   a["owned_training_targets"],a["owned_development_targets"])==(seed,arm,127,127,0,FIT,DEV),
                  "Original sealed arm dose differs.")
            inventory.append(dict(seed=seed,arm=arm,state="sealed",attempts=127,skips=0,applied=127,evaluated_targets=DEV))
    pair=root/"escrow"/f"seed-{SEED}"
    p=pair/KD
    check(sha(pair/"initial-state.json")==gate["final_pair_initial_sha256"]
          and sha(p/"restore.json")==gate["final_kd_restore_sha256"]
          and read(pair/"initial-state.json")==read(p/"restore.json")
          and (p/"student.latest.pt").stat().st_size==364171867 and sha(p/"fit-attempts.jsonl")==TRACE
          and not (p/"complete.json").exists() and not (pair/CAND).exists(),
          "Final exact partial/cold boundary changed.")
    inventory.append(dict(seed=SEED,arm=KD,state="partial_fit",attempts=31,skips=0,applied=31,
                     evaluated_targets=0,physical_targets=8109,pair_initial_sha256=gate["final_pair_initial_sha256"],
                     restore_sha256=gate["final_kd_restore_sha256"],trace_sha256=TRACE,original_budget_sha256=OLD_BUDGET,
                     checkpoint=dict(sha256=CHECKPOINT,applied=31,attempts=31,skips=0),sidecars=[]))
    inventory.append(dict(seed=SEED,arm=CAND,state="untouched",attempts=0,skips=0,applied=0,evaluated_targets=0,
                     pair_initial_sha256=gate["final_pair_initial_sha256"],checkpoint=None))
    return inventory,classify(rows,inventory)


def no_repeat_budget(base):
    class ExactFitBudget(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.next_step={f"seed-{SEED}/{KD}":32,f"seed-{SEED}/{CAND}":1}

        def update(self,arm,step,owned):
            check(arm in self.next_step and step==self.next_step[arm]<=127,
                  "A previously presented or out-of-order fitting cursor cannot be retried.")
            charged=super().update(arm,step,owned)
            self.next_step[arm]+=1
            return charged

    return ExactFitBudget


def execute(args,native,fit,mini,util,helper,old_gate,rows,gate,gate_sha,inventory,missing,started):
    dst=args.recovery_output
    dst.mkdir()
    copy_exact(args.recovery_grant,dst/"recovery-grant.json",gate_sha)
    pair=dst/"escrow"/f"seed-{SEED}"
    pair.mkdir(parents=True)
    budget=no_repeat_budget(util.Budget)(dst/"budget.jsonl",gate_sha,gate["limits"],WALL/60,args.stop_file)
    status="incomplete"
    closed=[]
    seal_sha=None
    physical_fit=0
    try:
        with (dst/"native-diagnostics.log").open("x",encoding="utf8") as log,redirect_stdout(log),redirect_stderr(log):
            actor,identity=native.setup(args,mini,util,helper,old_gate,dst)
            helper.write_json(dst/"identity.json",{"execution_id":ID,"pid":os.getpid(),"gate_sha256":gate_sha,
                              "runtime":identity["runtime"],"original_identity_sha256":OLD_IDENTITY,
                              "masked_inventory_sha256":MASK,"source_sha256":sources(),
                              "invocation":[sys.executable,*sys.argv]})
            reports={}
            for cell in missing:
                arm=cell["arm"]
                report=recover_one(actor=actor,original_fit=fit,args=args,helper=helper,util=util,row=rows[-1],
                    arm=arm,grant=gate,inventory=inventory,registered_rows=rows,old_root=args.output,
                    new_root=dst/"escrow",budget=budget,original_identity_sha=OLD_IDENTITY)
                reports[arm]=report
                closed.append(arm)
            init=read(pair/"initial-state.json")
            check(all(a["initialization_sha256"]==init["student_initialization_sha256"] and
                      a["teacher_sha256"]==init["teacher_sha256"]==TEACHER for a in reports.values()),
                  "Recovered pair differs in initialization or teacher.")
            check(sha(pair/"initial-state.json")==gate["final_pair_initial_sha256"]
                  and all(reports[a]["verified_amp_skips"]==0 and reports[a]["physical_attempts"]==127 for a in (KD,CAND)),
                  "Terminal native pair no longer closes the same no-repeat dose.")
            helper.write_json(pair/"seal.json",{"seed":SEED,"index":11,"arm_order":[KD,CAND],
                "initialization_sha256":init["student_initialization_sha256"],"teacher_sha256":TEACHER,
                "fit_tape_sha256":TAPE,"development_ownership_sha256":OWNERS,
                "paired_initial_state_sha256":sha(pair/"initial-state.json"),
                "arm_complete_sha256":{k:sha(pair/k/"complete.json") for k in reports}})
            seal_sha=sha(pair/"seal.json")
            charges=[r for r in util.records(budget.path) if r["event"]=="update_attempt"]
            physical_fit=sum(v["expected_owned_targets"] for v in charges)
            check(budget.eval_attempted==NEW_DEV and budget.attempts==len(charges)==NEW_UPDATES and physical_fit==NEW_OWNERS
                  and [v["logical_step"] for v in charges if v["arm"]==f"seed-{SEED}/{KD}"]==list(range(32,128))
                  and [v["logical_step"] for v in charges if v["arm"]==f"seed-{SEED}/{CAND}"]==list(range(1,128)),
                  "Recovered physical ledger repeats/misses joined scientific dose.")
            status="complete"
    except Exception:
        (dst/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    finally:
        charges=[r for r in util.records(budget.path) if r["event"]=="update_attempt"]
        physical_fit=sum(v["expected_owned_targets"] for v in charges)
        budget.close(status)
        helper.write_json(dst/"public-status.json",{"status":status,"seed":SEED,"pid":os.getpid(),
            "arms_completed":len(closed),"seal_sha256":seal_sha,"recovery_gate_sha256":gate_sha,
            "original_gate_sha256":GATE,"decision_lock_sha256":LOCK,"original_terminal_sha256":FIRST_TERMINAL,
            "new_physical_attempts":budget.attempts,"new_scored_targets":budget.eval_attempted,"new_fit_targets":physical_fit,
            "inner_wall_s":time.monotonic()-started,"no_outcomes_released":True})
    return 0 if status=="complete" else 1


def main():
    started=time.monotonic()
    first=argparse.ArgumentParser(add_help=False)
    first.add_argument("--original-runner-dir",type=Path,required=True)
    preliminary,_=first.parse_known_args()
    native,fit=checked_source(preliminary.original_runner_dir.resolve())
    p=argparse.ArgumentParser(parents=[first],description=__doc__)
    for name in (*native.PATHS,"stop-file","recovery-grant","recovery-review","original-terminal",
                 "original-outer","masked-inventory","recovery-output"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=name!="stop-file")
    p.add_argument("--owner-id",required=True)
    p.add_argument("--recovery-grant-sha256",required=True)
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop",gate_sha256=GATE)
    args=p.parse_args()
    _,mini,util,helper,linked=native.pilot.sources(args)
    ordered=native.checked_roster(read(args.roster))
    own={"source_sha256":{**linked,"run_confirmation.py":sha(native.__file__)}}
    old_gate,_,rows,_=native.authorize(args,util,own,ordered)
    check_public(read(args.masked_inventory),read(args.original_terminal))
    g=read(args.recovery_grant)
    gate_sha=authorize(args,g,rows,util)
    with util.lock(args.output.parent/".eff-family-remote-gpu.lock"):
        inventory,missing=derive_inventory(args.output,g,rows)
        return execute(args,native,fit,mini,util,helper,old_gate,rows,g,gate_sha,inventory,missing,started)


if __name__=="__main__":
    raise SystemExit(main())
