"""Read confirmed article values only after the two-job technical closure and exact prefix pass."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
from confirmation_outcomes import KD,R1,ROSTER,REFERENCE,git_json,reduce


def raw(ref):
    return subprocess.check_output(["git","show",ref])


def digest(b):
    return hashlib.sha256(b).hexdigest()


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def validate_closed(spec):
    def read(k):
        x=spec[k]
        return git_json(x["ref"],x["sha256"])
    gate=json.loads(raw("f64c0de19bbd53e8db8bc5b7ff2f2131b0056f69:research/protocols/W2-SMALL-R1-C-R2-gate.json"))
    require(gate==read("new_gate") and gate["independent_source_review_sha256"]=="be33fa6e061300d05f428d8d596c953db9919a1c5e18dc3bfb279fba3741349f","Wrong grant or source.")
    prefix=read("prefix")
    expected="3c9058e941c079186155a9042a811409614a8ab064c564a66339e5b27ce3033b"
    require(prefix["schema"]=="W2-SMALL-R1-C-R2-prefix-custody-v1" and prefix["seed"]==176950108 and prefix["arm"]==KD and prefix["normalized_line_endings"] is False,"Wrong prefix witness.")
    require(prefix["actual_preserved_source_sha256"]==prefix["actual_recovered_first_31_sha256"]==prefix["independently_mounted_mirror_sha256"]==expected,"Incomplete three-way native byte proof.")
    require(prefix["scientific_endpoint_files_opened"]==0 and prefix["original_prefix_raw_line_count"]==31 and prefix["additional_recovery_raw_line_count"]==96 and prefix["original_bytes"]==prefix["recovered_first_31_bytes"]>0,"Wrong cursor-bound prefix.")
    u=read("union")
    require((u["distinct_final_pairs"],u["distinct_final_arms"],u["final_scientific_updates"],u["fit_owners"],u["development_owners"],u["replayed_first_job_fit_owners"],u["score_values_opened"])==(11,22,2794,725472,2597760,0,False),"Original cohort not completely verified.")
    old,new=read("old_status"),read("new_status")
    first,last=read("old_observer"),read("new_observer")
    require(spec["old_observer"]["sha256"]==gate["original_outer_sha256"] and spec["old_status"]["sha256"]==gate["original_public_status_sha256"],"First resource/custody source changed.")
    require((old["locked_n"],old["pairs_closed"],old["arms_closed"],old["physical_attempts"],old["score_targets"])==(11,10,20,2571,2361600),"First job counters differ.")
    require((new["status"],new["arms_completed"],new["seed"],new["new_physical_attempts"],new["new_fit_targets"],new["new_scored_targets"],new["no_outcomes_released"])==("complete",2,176950108,223,57843,236160,True),"Second job counters differ.")
    require(new["recovery_gate_sha256"]==spec["new_gate"]["sha256"] and new["decision_lock_sha256"]==gate["decision_lock_sha256"] and new["original_terminal_sha256"]==gate["original_terminal_sha256"],"Wrong recovery lineage.")
    require(first["exit_code"]==1 and first["job_active_processes_at_exit"]==0 and first["elapsed_process_s"]==u["first_job_wall_s"]==1623.170999999973,"Invalid original outer.")
    require(last["exit_code"]==0 and last["active_at_exit"]==0 and last["synthetic"] is False and last["hard_timeout"] is False and last["monitor_error"] is False and last["matched_argv"] is True and last["supervisor_sha256"]==gate["supervisor_sha256"] and last["native_pid"]==new["pid"]!=first["native_pid"] and 0<new["inner_wall_s"]<=last["elapsed_process_s"]==u["recovery_job_wall_s"]<=300,"Invalid second outer.")
    require(math.fsum([u["first_job_wall_s"],u["recovery_job_wall_s"]])==u["both_jobs_wall_s"],"Charged clocks inconsistent.")
    roster=git_json(ROSTER,"a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0")
    keys=[(r["index"],r["master_seed"],arm,"first_job" if r["index"]<=10 else "recovery") for r in roster["confirmation"][:11] for arm in r["arm_order"]]
    require(keys==[(c["index"],c["seed"],c["arm"],c["stage"]) for c in u["cells"]],"Incomplete membership.")
    return roster,u,gate,old,new


def compute(spec):
    roster,u,gate,old,new=validate_closed(spec)
    # This is the first read of an outcome-bearing file. The native union hashes all 616 sidecars.
    pack=git_json(spec["compact"]["ref"],spec["compact"]["sha256"])
    members=pack["native_members"]
    require(pack["stage"]=="confirmation" and len(members)==22 and len(pack["pairs"])==11,"Incomplete compact.")
    require(pack["roster_sha256"]=="a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0" and pack["tape_sha256"]=="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513" and pack["owner_reference_sha256"]=="0572461a498bf63319b73dbccc7898cf98ad1c932f5e92c85a4fc8c7bb0efdcf","Roster/tape/articles differ.")
    require(pack["source_status_sha256"]==[spec["old_status"]["sha256"],spec["new_status"]["sha256"]] and pack["closing_index_sha256"]==[old["cohort_commitment_sha256"],new["seal_sha256"]] and pack["closing_receipt_types"]==["ten_pair_closing_index","last_pair_seal"],"Incorrect compact links to disjoint native sources.")
    require(len(pack["jobs"])==2 and {j["outer_sha256"]:j["outer_wall_s"] for j in pack["jobs"]}=={spec["old_observer"]["sha256"]:u["first_job_wall_s"],spec["new_observer"]["sha256"]:u["recovery_job_wall_s"]},"Compact resource mismatch.")
    endpoints=[(p["index"],p["master_seed"],arm,p["seal_sha256"],p["arms"][arm]) for p in pack["pairs"] for arm in p["arm_order"]]
    for member,cell,(i,seed,arm,seal,vals) in zip(members,u["cells"],endpoints,strict=True):
        require(all(member[k]==v for k,v in cell.items()) and (cell["index"],cell["seed"],cell["arm"],cell["seal_sha256"],cell["complete_sha256"],cell["endpoint_sha256"])==(i,seed,arm,seal,vals["complete_sha256"],vals["endpoint_sha256"]),"Native digest does not match compact.")
        require(len(member["article_sha256"])==len(set(member["article_sha256"]))==28 and all(len(h)==64 and int(h,16)>0 for h in member["article_sha256"]),"Missing article digest.")
        require(vals["physical_attempts"]==127 and vals["physical_training_target_presentations"]==32976,"Arm dose differs.")
    decision=json.loads(raw("76ac6e1dc53ee7646d4b2f381d3a2bed4fa271c3:workstreams/reviewer/language_small_effect/PILOT_DECISION.json"))
    ref=git_json(REFERENCE,pack["owner_reference_sha256"])
    results=reduce(pack,decision,roster,ref["articles"])
    primary=results["primary28"]; inf=primary["seed_inference"]; sensitivity=results["sensitivity26"]
    return {"target":"W2-SMALL-R1-C fixed eleven-seed conditional development experiment","decision":"scientifically_verified_complete_locked_cohort","reviewer_id":"01a20188-c71a-7c51-9938-ddccdca93cd0","sources":spec,"primary":inf,"seed_delta_nats":primary["per_seed_delta"],"negative_seed_count":sum(d<0 for d in primary["per_seed_delta"].values()),"positive_seed_count":sum(d>0 for d in primary["per_seed_delta"].values()),"per_arm_seed_mean_nll":primary["mean_arm_nll_over_seeds"],"pooled_seed_geometric_perplexity_ratio":math.exp(inf["paired_mean"]),"primary_leave_one_article_out_range":list(__import__("numpy").sort(list(primary["leave_one_article_out_paired_mean"].values()))[[0,-1]]),"fixed26":sensitivity["seed_inference"],"article_sensitivities":results,"resource":{"original_wall_s":u["first_job_wall_s"],"recovery_wall_s":u["recovery_job_wall_s"],"whole_confirmation_wall_s":u["both_jobs_wall_s"],"pilot_wall_s_separate":938.4679999999935,"wave_before_recovery_s":gate["prior_physical_wave_s"],"wave_at_return_s":math.fsum([gate["prior_physical_wave_s"],u["recovery_job_wall_s"]]),"original_updates":2571,"additional_updates":223,"sum_distinct_updates":2794,"raw_prefix_preserved":31,"training_target_presentations":725472,"development_target_presentations":2597760,"full_article_sidecars_verified":616},"interpretation":"The registered comparison isolates adding the normalized global R1 loss to ordinary KD on the same fixed training tape and 28 public development articles. Inference covers paired training seeds. Article resampling and the fixed 26-article calculation are sensitivities. The eight variance-pilot pairs are excluded. The comparison does not test full-paper settings, a new corpus, a protected test, physical quantum execution or specificity versus a different classical relation.","verification_method":"Independent registered Fraction-based paired reducer and t interval, cross-checked with centered floating covariance and scipy t.ppf. Source-bound union and independently retained raw prefix checks precede the first compact read."}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("references",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args(); result=compute(json.loads(a.references.read_bytes()))
    a.output.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps({"primary":result["primary"],"fixed26":result["fixed26"],"negative_seed_count":result["negative_seed_count"],"resource":result["resource"]},allow_nan=False))
