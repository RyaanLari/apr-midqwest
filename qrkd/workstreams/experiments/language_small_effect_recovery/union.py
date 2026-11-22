"""Prove complete, unique native cohort closure from the preserved first and second Jobs."""

import argparse
import json
import math
from pathlib import Path

from dispatch import (CAND, DEV, FIRST_TERMINAL, GATE, KD, LOCK, NEW_DEV, NEW_OWNERS, NEW_UPDATES,
                      OLD_BUDGET, OLD_OUTER, OLD_WALL, OWNERS, SEED, TAPE, TEACHER, WALL)
from recover import read,sha
from scope import check,journal


def bound(path,expected):
    check(sha(path)==expected,"An original or recovered JSON member changed.")
    return read(path)


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def closing(original,recovery,old_outer,new_outer,new_outer_sha,original_terminal,gate,gate_sha):
    prior=bound(original_terminal,FIRST_TERMINAL)
    outer=bound(old_outer,OLD_OUTER)
    later=bound(new_outer,new_outer_sha)
    final=read(recovery/"public-status.json")
    recovered_id=read(recovery/"identity.json")
    check(prior["status"]=="incomplete" and prior["pairs_completed"]==10 and prior["arms_completed"]==20
          and prior["exit_code"]==outer["exit_code"]==1
          and prior["job_active_processes_at_exit"]==outer["job_active_processes_at_exit"]==0
          and prior["elapsed_process_s"]==outer["elapsed_process_s"]==OLD_WALL,
          "Wrong immutable first-Job administrative close.")
    check(final["recovery_gate_sha256"]==recovered_id["gate_sha256"]==gate_sha
          and final["original_gate_sha256"]==GATE and final["decision_lock_sha256"]==LOCK
          and final["status"]=="complete" and final["seed"]==SEED and final["arms_completed"]==2
          and final["original_terminal_sha256"]==FIRST_TERMINAL
          and final["new_physical_attempts"]==NEW_UPDATES and final["new_fit_targets"]==NEW_OWNERS
          and final["new_scored_targets"]==NEW_DEV and final["no_outcomes_released"] is True
          and recovered_id["source_sha256"]==gate["recovery_source_sha256"],
          "Wrong recovered native closure.")
    duration=later["elapsed_process_s"]
    check(later["packet"]=="W2-SMALL-R1-C-R2" and later["synthetic"] is False
          and later["native_pid"]==final["pid"]==recovered_id["pid"] and final["pid"]!=prior["native_pid"]
          and later["exit_code"]==0 and later["active_at_exit"]==0 and later["hard_timeout"] is False
          and later["monitor_error"] is False and later["matched_argv"] is True
          and later["started_utc"]>=prior["finished_utc"]
          and 0<final["inner_wall_s"]<=duration<=WALL and math.isfinite(duration)
          and later["supervisor_sha256"]==gate["supervisor_sha256"],
          "Recovery lacks a distinct successful process with verified bounded outer time.")
    return final,duration


def terminal_union(*,original,recovery,old_outer,new_outer,new_outer_sha,original_terminal,rows,gate,gate_sha):
    final,new_wall=closing(original,recovery,old_outer,new_outer,new_outer_sha,original_terminal,gate,gate_sha)
    old_index=bound(original/"escrow"/"closing-index.json",gate["original_closing_index_sha256"])
    check(len(rows)==11 and len(old_index)==10 and rows[-1]["master_seed"]==SEED,"Wrong fixed cohort prefix.")
    check(sha(original/"budget.jsonl")==OLD_BUDGET and sha(recovery/"recovery-grant.json")==gate_sha,
          "Historical budget or recovered grant changed.")
    old_budget=lines(original/"budget.jsonl")
    new_budget=lines(recovery/"budget.jsonl")
    expected_targets=[2361600,NEW_DEV]
    expected_fits=[2571,NEW_UPDATES]
    expected_owner=[667629,NEW_OWNERS]
    for source,expected_fit,expected_eval,expected_fit_owner,expected_gate,expected_status in zip(
            (old_budget,new_budget),expected_fits,expected_targets,expected_owner,(GATE,gate_sha),
            ("paused_partial","complete"),strict=True):
        fits=[v for v in source if v["event"]=="update_attempt"]
        scores=[v for v in source if v["event"]=="evaluation_attempt"]
        check(source[0]["event"]=="launch" and source[-1]["event"]=="exit" and source[-1]["status"]==expected_status
              and all(v["gate_sha256"]==expected_gate for v in source)
              and len(fits)==expected_fit and [v["global_attempt"] for v in fits]==list(range(1,expected_fit+1))
              and sum(v["expected_owned_targets"] for v in fits)==expected_fit_owner
              and sum(v["owned_targets"] for v in scores)==expected_eval,
              "Native scientific/physical ledgers are not complete and disjoint.")
    witness=bound(original/"fit-witness.json","837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791")["steps"]
    plan=read(original/"registered-pilot-plan.json") if (original/"registered-pilot-plan.json").exists() else None
    check(plan is None,"Original continuation process used a pilot configuration.")
    development=read(original/"legacy-lu1-construction-plan.json")["development"]
    check(development["ownership_sha256"]==OWNERS and development["owned_targets"]==DEV
          and len(development["articles"])==28,"The fixed development cohort changed.")
    entries=[(original/"escrow",v) for v in old_index]
    entries.append((recovery/"escrow",{"seed":SEED,"index":11,"seal_sha256":final["seal_sha256"]}))
    cells=[]
    inits=set()
    for (directory,entry),row in zip(entries,rows,strict=True):
        seed=row["master_seed"]
        index=row["index"]
        check((entry["seed"],entry["index"])==(seed,index),"Cohort order differs.")
        pair=directory/f"seed-{seed}"
        seal=bound(pair/"seal.json",entry["seal_sha256"])
        bound(pair/"initial-state.json",seal["paired_initial_state_sha256"])
        init=seal["initialization_sha256"]
        check((seal["seed"],seal["index"],seal["arm_order"])==(seed,index,row["arm_order"])
              and init not in inits and (seal["teacher_sha256"],seal["fit_tape_sha256"],
              seal["development_ownership_sha256"])==(TEACHER,TAPE,OWNERS),"Pair identity differs.")
        inits.add(init)
        for arm in row["arm_order"]:
            home=pair/arm
            h=seal["arm_complete_sha256"][arm]
            meta=bound(home/"complete.json",h)
            label=f"seed-{seed}/{arm}"
            check((meta["seed"],meta["arm"],meta["label"],meta["scientific_updates"],meta["physical_attempts"],
                   meta["verified_amp_skips"],meta["owned_training_targets"],meta["physical_training_target_presentations"],
                   meta["owned_development_targets"])==(seed,arm,label,127,127,0,32976,32976,DEV)
                  and (meta["initialization_sha256"],meta["teacher_sha256"],meta["fit_tape_sha256"],
                       meta["ownership_sha256"])==(init,TEACHER,TAPE,OWNERS)
                  and (meta["coefficient"],meta["relation_occurrences"])==((0,0) if arm==KD else (.025,507)),
                  "Terminal native coefficient, seed, teacher or scientific dose differs.")
            traces=home/"fit-attempts.jsonl"
            check(sha(traces)==meta["fit_attempts_sha256"]
                  and sha(home/"restore.json")==meta["initial_state_sha256"]==seal["paired_initial_state_sha256"],
                  "Per-arm native trace or initialization altered.")
            attempts=[v for ledger in (old_budget,new_budget) for v in ledger
                      if v["event"]=="update_attempt" and v["arm"]==label]
            status=journal(lines(traces),attempts,witness)
            check(status[-1]==(127,0,127,32976),"A paid optimizer cursor was repeated, dropped or moved.")
            articles=[v for ledger in (old_budget,new_budget) for v in ledger
                      if v["event"]=="evaluation_attempt" and v["arm"]==label]
            check([(v["doc_id"],v["owned_targets"],v["logical_step"]) for v in articles]
                   ==[(v["document_id"],v["owned_targets"],127) for v in development["articles"]],
                  "The original fixed article owners were rescored or omitted.")
            cp=home/"student.latest.pt"
            check(cp.stat().st_size==meta["checkpoint_bytes"] and sha(cp)==meta["checkpoint_sha256"]
                  and sha(home/"endpoint-0127.json")==meta["endpoint_sha256"] and len(meta["article_sha256"])==28
                  and all(sha(home/"dev-step-0127"/f"article-{i:02d}.json")==dig
                          for i,dig in enumerate(meta["article_sha256"])),
                  "A retained endpoint/checkpoint or original sidecar hash changed.")
            cells.append({"stage":"first_job" if index<11 else "recovery","seed":seed,"arm":arm,"index":index,
                          "seal_sha256":entry["seal_sha256"],"complete_sha256":h,"endpoint_sha256":meta["endpoint_sha256"]})
    check(len(cells)==len({(v["seed"],v["arm"]) for v in cells})==22,"Duplicate or omitted fixed endpoint.")
    return {"distinct_final_arms":22,"distinct_final_pairs":11,"final_scientific_updates":2794,
            "fit_owners":725472,"development_owners":2597760,"first_job_wall_s":OLD_WALL,"recovery_job_wall_s":new_wall,
            "both_jobs_wall_s":math.fsum((OLD_WALL,new_wall)),"replayed_first_job_fit_owners":0,
            "cells":cells,"score_values_opened":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("original","recovery","old-outer","new-outer","original-terminal","rows","gate","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--new-outer-sha256",required=True)
    p.add_argument("--gate-sha256",required=True)
    a=p.parse_args()
    gate=bound(a.gate,a.gate_sha256)
    check(not a.output.exists() and not a.output.resolve().is_relative_to(a.original.resolve()),
          "The union has to use a fresh receipt path outside the original.")
    result=terminal_union(original=a.original,recovery=a.recovery,old_outer=a.old_outer,new_outer=a.new_outer,
                          new_outer_sha=a.new_outer_sha256,original_terminal=a.original_terminal,rows=read(a.rows),
                          gate=gate,gate_sha=a.gate_sha256)
    with a.output.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="cells"},allow_nan=False))


if __name__=="__main__":
    main()
