"""Resolve a completely authenticated two-Job confirmation, using the registered scientific reducer."""
import argparse
import json
import math
from pathlib import Path
import sys

import field
from field import r

FIRST_JOB_TERMINAL=("ea38ecd8435030c080581cf1ebfc51ce245a3232:handoff/language-small-effect-v1/peer/device/CONFIRMATION-TERMINAL.json",
                    "2f97de5e62db2c0104ec588208ce5888bafaa0df21cb7a1f3fe06fd47e86b4dc")


def load_verified(spec):
    return r.decode(field.git_blob(spec["ref"],spec["sha256"]))


def ensure_closed(source,rows):
    """The six public operating/union receipts must all pass before reading the compact file."""
    check=r.require
    old=load_verified(source["old_status"])
    new=load_verified(source["new_status"])
    first=load_verified(source["old_observer"])
    last=load_verified(source["new_observer"])
    grant=load_verified(source["new_gate"])
    u=load_verified(source["union"])
    prefix=load_verified(source["prefix"])
    expected_prefix="3c9058e941c079186155a9042a811409614a8ab064c564a66339e5b27ce3033b"
    check(prefix["actual_preserved_source_sha256"]==prefix["actual_recovered_first_31_sha256"]==
          prefix["independently_mounted_mirror_sha256"]==expected_prefix and
          (prefix["original_prefix_updates"],prefix["original_prefix_owners"],prefix["new_kd_updates"],
           prefix["new_kd_owners"],prefix["reconstructed_kd_updates"])==(31,8109,96,24867,127)
          and prefix["scientific_endpoint_files_opened"]==0,"Original KD prefix was not conserved")
    original=r.decode(field.git_blob(*FIRST_JOB_TERMINAL))
    check(len(rows)==11 and (u["distinct_final_pairs"],u["distinct_final_arms"],u["final_scientific_updates"],
          u["fit_owners"],u["development_owners"],u["replayed_first_job_fit_owners"],u["score_values_opened"])
          ==(11,22,2794,725472,2597760,0,False),"Whole 22-cell union is absent")
    check(old["gate_sha256"]==new["original_gate_sha256"]==field.GATE[1] and
          new["decision_lock_sha256"]=="1ac2946a8ec3ba43d9058ea12b4336663e435e4449eaabe36c3d5ecfd56f8610"
          and new["recovery_gate_sha256"]==source["new_gate"]["sha256"] and
          (old["locked_n"],old["pairs_closed"],old["arms_closed"],old["physical_attempts"],old["score_targets"])
          ==(11,10,20,2571,2361600) and old["status"]!="complete","Original closure differs")
    check(grant["status"]=="authorized" and grant["original_gate_sha256"]==field.GATE[1]
          and grant["original_outer_sha256"]==source["old_observer"]["sha256"] and
          grant["original_public_status_sha256"]==source["old_status"]["sha256"] and
          grant["original_terminal_sha256"]==new["original_terminal_sha256"]==FIRST_JOB_TERMINAL[1] and
          old["cohort_commitment_sha256"]==grant["original_closing_index_sha256"],"Recovery grant lost first Job custody")
    check((new["status"],new["seed"],new["arms_completed"],new["new_physical_attempts"],
           new["new_fit_targets"],new["new_scored_targets"],new["no_outcomes_released"])
          ==("complete",rows[-1]["master_seed"],2,223,57843,236160,True),"Recovery pair incomplete")
    check(first["elapsed_process_s"]==original["elapsed_process_s"]==u["first_job_wall_s"]==1623.170999999973
          and first["exit_code"]==original["exit_code"]==1 and first["job_active_processes_at_exit"]==0 and
          last["elapsed_process_s"]==u["recovery_job_wall_s"] and 0<new["inner_wall_s"]<=last["elapsed_process_s"]
          and last["exit_code"]==0 and last["active_at_exit"]==0 and last["matched_argv"] is True and
          last["hard_timeout"] is False and last["synthetic"] is False and last["native_pid"]==new["pid"]
          and last["started_utc"]>=original["finished_utc"] and last["supervisor_sha256"]==grant["supervisor_sha256"]
          and last["native_pid"]!=original["native_pid"],"Two distinct bounded physical Jobs failed")
    check(math.fsum([first["elapsed_process_s"],last["elapsed_process_s"]])==u["both_jobs_wall_s"],
          "Measured physical wall charges disagree")
    expected=[(row["index"],row["master_seed"],arm,"first_job" if row["index"]<11 else "recovery")
              for row in rows for arm in row["arm_order"]]
    check([(c["index"],c["seed"],c["arm"],c["stage"]) for c in u["cells"]]==expected,"Incomplete ordered endpoint membership")
    for c in u["cells"]:
        for k in ("seal_sha256","complete_sha256","endpoint_sha256"):
            r.digest(c[k])
    return old,new,u


def check_compact(pack,source,old,new,u,roster,refs):
    r.validate_pack(pack,"confirmation",roster,refs,11)
    r.require(pack["lock_sha256"]==field.LOCK[1] and pack["source_status_sha256"]==
              [source["old_status"]["sha256"],source["new_status"]["sha256"]] and pack["closing_index_sha256"]
              ==[old["cohort_commitment_sha256"],new["seal_sha256"]],"Compact detached from both native Job closures")
    cells=[(p["index"],p["master_seed"],arm,p["seal_sha256"],p["arms"][arm]["complete_sha256"],p["arms"][arm]["endpoint_sha256"])
           for p in pack["pairs"] for arm in p["arm_order"]]
    r.require(cells==[(c["index"],c["seed"],c["arm"],c["seal_sha256"],c["complete_sha256"],c["endpoint_sha256"])
                      for c in u["cells"]],"Stage compact lost one or more native endpoint digests")
    r.require(pack["closing_receipt_types"]==["ten_pair_closing_index","last_pair_seal"],"Wrong closure types")
    members=pack["native_members"]
    r.require(len(members)==22,"Missing per-arm native member inventories")
    for member,cell in zip(members,u["cells"],strict=True):
        r.require(all(member[k]==v for k,v in cell.items()) and len(member["article_sha256"])==len(refs)==28,
                  "Wrong source/member provenance")
        for h in member["article_sha256"]:r.digest(h)
    jobs={j["outer_sha256"]:j["outer_wall_s"] for j in pack["jobs"]}
    r.require(len(pack["jobs"])==len(jobs)==2 and jobs=={source["old_observer"]["sha256"]:u["first_job_wall_s"],
              source["new_observer"]["sha256"]:u["recovery_job_wall_s"]},"Wrong physical allocations")
    r.require(sum(a["physical_attempts"] for p in pack["pairs"] for a in p["arms"].values())==2794 and
              sum(a["physical_training_target_presentations"] for p in pack["pairs"] for a in p["arms"].values())
              ==725472,"Final 31 continuation-prefix updates were duplicated or lost")


def scientific(pack,refs,summarize):
    table=r.reduce_stage(pack,refs,summarize)
    cross=field.concordance(pack,refs,table)
    inf=table["registered_confirmation"]
    delta=inf["paired_mean"];lo,hi=inf["ci95"]
    m=-math.log(1.9547/1.9573);m2=-math.log(1.9515/1.9573)
    display={"signed_t":delta/inf["se"] if inf["se"] else None,
             "t_undefined_if_zero_sd":inf["se"]==0,"paired_mean_ppl_percentage":100*math.expm1(delta),
             "ppl_ratio_ci95":[math.exp(lo),math.exp(hi)],"magnitude_original_paper_nats":m,
             "magnitude_revised_context_nats":m2,"absolute_point_divided_by_original_magnitude":abs(delta)/m,
             "interval_halfwidth_divided_by_original_magnitude":inf["ci_half_width"]/m,
             "signed_nats_convention":"candidate minus ordinary KD; negative favors candidate"}
    return {"per_seed_and_article_table":table,"crosscheck":cross,"presentation":display}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    parser.add_argument("--reviewer-dir",type=Path,default=r.ROOT/"workstreams/reviewer/language_small_effect")
    args=parser.parse_args()
    roster,refs=r.public()
    n,_,_=field.authority(roster,refs);r.require(n==11,"Locked N differs")
    source=r.decode(args.release.read_bytes())
    old,new,u=ensure_closed(source,roster["confirmation"][:11])
    pack=load_verified(source["compact"])
    check_compact(pack,source,old,new,u,roster,refs)
    result=scientific(pack,refs,r.reviewer_inference(args.reviewer_dir))
    output={"stage":"confirmation","source":source,"paired_comparison":result,"physical":r.resource_ledger([pack]),
            "two_job_union":{k:v for k,v in u.items() if k!="cells"},
            "charged_process_wall_s":[u["first_job_wall_s"],u["recovery_job_wall_s"]],
            "physical_updates_by_job":[old["physical_attempts"],new["new_physical_attempts"]],
            "first_job_unfinished_then_reused_prefix_updates":31,
            "scored_targets_by_job":[old["score_targets"],new["new_scored_targets"]],
            "verified_native_article_members":sum(len(m["article_sha256"]) for m in pack["native_members"]),
            "postmask_source":"5f9d21b9f2655e3ef89c8565da175ec7c3b126b3",
            "native_union_source":"a9505f5","pilot_in_primary":False}
    sys.stdout.buffer.write((json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
