"""Peer-only execution entry point. A new explicit recovery gate is required for model work."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from scope import classify, check, GATE, LOCK
from recover import read, recover_one, sha

HERE=Path(__file__).resolve().parent
SOURCE_NAMES=("dispatch.py","scope.py","recover.py")
ORIGINAL={"contract.py":"96f5ad40cd1740deb31ea66de951022c4ced24ebad568291f8665c756b29382a",
          "fit.py":"06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
          "run_pilot.py":"782ef55b079e773400dc44ddbe5d6ccb30907a54d7b323ce5936f7486cf018bc",
          "run_confirmation.py":"5e0450a24f95edca3a7e3c5a15537d6e55e8afaa69041234df776f17d9dcdc56"}
FIRST_TERMINAL="2f97de5e62db2c0104ec588208ce5888bafaa0df21cb7a1f3fe06fd47e86b4dc"


def checked_source(directory):
    check(all(sha(directory/name)==h for name,h in ORIGINAL.items()),"Original scientific source mismatch")
    sys.path.insert(0,str(directory))
    native=importlib.import_module("run_confirmation")
    fit=importlib.import_module("fit")
    for name in ("contract","fit","run_pilot","run_confirmation"):
        check(Path(sys.modules[name].__file__).resolve()==(directory/(name+".py")).resolve(),
              "Wrong imported original module")
    return native,fit


def scope(args,gate,inventory,rows,util):
    old=read(args.original_terminal)
    check(sha(args.original_terminal)==FIRST_TERMINAL and old["elapsed_process_s"]==1623.170999999973
          and old["pairs_completed"]==10 and old["arms_completed"]==20 and old["exit_code"]==1 and
          old["job_active_processes_at_exit"]==0,"Original Job has no valid incomplete terminal")
    check(sha(args.recovery_grant)==args.recovery_grant_sha256 and gate["status"]=="authorized" and
          gate["schema"]=="W2-SMALL-R1-C-R2-grant-v1" and gate["execution_id"]=="W2-SMALL-R1-C-R2" and
          gate["original_terminal_sha256"]==FIRST_TERMINAL and gate["original_gate_sha256"]==GATE and
          gate["decision_lock_sha256"]==LOCK and gate["administrative_stop_verified"] is True and
          gate["recovery_source_sha256"]=={name:sha(HERE/name) for name in SOURCE_NAMES} and
          sha(args.masked_inventory)==gate["masked_inventory_sha256"] and
          sha(args.recovery_review)==gate["independent_source_review_sha256"],"Missing exact independent/grant binding")
    check(gate["owner_id"]==args.owner_id and gate["logical_cpu"]==args.cpu_core==4 and gate["max_invocations"]==1
          and gate["machine_node_sha256"]==util.machine_fingerprint() and
          gate["output_path_sha256"]==util.output_fingerprint(args.recovery_output),"Wrong new output or owner")
    check(sha(args.output/"identity.json")==gate["original_identity_sha256"]
          and sha(args.output/"budget.jsonl")==gate["original_budget_sha256"] and
          sha(args.output/"public-status.json")==gate["original_public_status_sha256"] and
          sha(args.output/"escrow"/"closing-index.json")==gate["original_closing_index_sha256"],
          "Original operating records differ")
    missing=classify(rows,inventory)
    check(len(missing)==2 and all(c["seed"]==rows[-1]["master_seed"] for c in missing) and
          gate["missing_slots"]==[[c["seed"],c["arm"]] for c in missing],"Scope exceeds last locked pair")
    limits=gate["limits"]
    check(0<limits["max_utility_wall_s"]<=600 and 0<limits["reserve_drain_s"]<limits["max_utility_wall_s"]
          and limits["max_utility_updates"]==sum(130-c["attempts"] for c in missing)
          and limits["max_evaluation_targets"]==sum(118080-c["evaluated_targets"] for c in missing),
          "Remaining physical limits disagree")
    check(not args.recovery_output.exists() and args.recovery_output.parent==args.output.parent,
          "Fresh isolated sibling directory required")
    return missing


def main():
    start=time.monotonic()
    first=argparse.ArgumentParser(add_help=False)
    first.add_argument("--original-runner-dir",type=Path,required=True)
    preliminary,_=first.parse_known_args()
    native,fit=checked_source(preliminary.original_runner_dir.resolve())
    p=argparse.ArgumentParser(parents=[first],description=__doc__)
    for name in (*native.PATHS,"stop-file","recovery-grant","recovery-review","original-terminal",
                 "masked-inventory","recovery-output"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=name!="stop-file")
    p.add_argument("--owner-id",required=True);p.add_argument("--recovery-grant-sha256",required=True)
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop",gate_sha256=GATE)
    args=p.parse_args()
    _,mini,util,helper,linked=native.pilot.sources(args)
    ordered=native.checked_roster(read(args.roster))
    own={"source_sha256":{**linked,"run_confirmation.py":sha(native.__file__)}}
    old_gate,_,rows,_=native.authorize(args,util,own,ordered)
    g=read(args.recovery_grant);inv=read(args.masked_inventory)
    missing=scope(args,g,inv["cells"],rows,util)
    dst=args.recovery_output
    with util.lock(args.output.parent/".eff-family-remote-gpu.lock"):
        dst.mkdir()
        helper.write_json(dst/"recovery-grant.json",g)
        pair=dst/"escrow"/f"seed-{rows[-1]['master_seed']}"
        pair.mkdir(parents=True)
        budget=util.Budget(dst/"budget.jsonl",args.recovery_grant_sha256,g["limits"],
                           g["limits"]["max_utility_wall_s"]/60,args.stop_file)
        status="incomplete"; closed=[]; seal_sha=None
        try:
            with (dst/"native-diagnostics.log").open("x",encoding="utf8") as log,redirect_stdout(log),redirect_stderr(log):
                actor,identity=native.setup(args,mini,util,helper,old_gate,dst)
                helper.write_json(dst/"recovery-source.json",{"old_identity_sha256":g["original_identity_sha256"],
                                  "masked_inventory_sha256":g["masked_inventory_sha256"],"runtime":identity["runtime"]})
                reports={}
                for cell in missing:
                    arm=cell["arm"]
                    report=recover_one(actor=actor,original_fit=fit,args=args,helper=helper,util=util,row=rows[-1],
                        arm=arm,grant=g,inventory=inv["cells"],registered_rows=rows,old_root=args.output,
                        new_root=dst/"escrow",budget=budget,original_identity_sha=g["original_identity_sha256"])
                    reports[arm]=report;closed.append(arm)
                init=read(pair/"initial-state.json")
                check(all(a["initialization_sha256"]==init["student_initialization_sha256"] and
                          a["teacher_sha256"]==init["teacher_sha256"] for a in reports.values()),
                      "Recovered pair differs in initialization or teacher")
                helper.write_json(pair/"seal.json",{"seed":rows[-1]["master_seed"],"index":11,
                    "arm_order":rows[-1]["arm_order"],"initialization_sha256":init["student_initialization_sha256"],
                    "teacher_sha256":init["teacher_sha256"],"fit_tape_sha256":init["fit_tape_sha256"],
                    "development_ownership_sha256":init["ownership_sha256"],
                    "paired_initial_state_sha256":sha(pair/"initial-state.json"),
                    "arm_complete_sha256":{k:sha(pair/k/"complete.json") for k in reports}})
                seal_sha=sha(pair/"seal.json")
                check(budget.eval_attempted==g["limits"]["max_evaluation_targets"] and budget.attempts==
                      sum(reports[c["arm"]]["physical_attempts"]-c["attempts"] for c in missing),
                      "Recovered physical ledger disagrees")
                status="complete"
        finally:
            budget.close(status)
            helper.write_json(dst/"public-status.json",{"status":status,"seed":rows[-1]["master_seed"],
                "arms_completed":len(closed),"seal_sha256":seal_sha,"recovery_gate_sha256":args.recovery_grant_sha256,
                "original_gate_sha256":GATE,"decision_lock_sha256":LOCK,"original_terminal_sha256":FIRST_TERMINAL,
                "new_physical_attempts":budget.attempts,"new_scored_targets":budget.eval_attempted,
                "inner_wall_s":time.monotonic()-start})
    return 0 if status=="complete" else 1


if __name__=="__main__":
    raise SystemExit(main())
