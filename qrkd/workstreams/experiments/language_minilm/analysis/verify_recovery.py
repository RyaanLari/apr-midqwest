"""Verify the native MiniLM original/continued receipt and physical cost without loading models."""

import argparse
from hashlib import file_digest
import importlib.util
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
UTILITY=HERE.parent.parent/"language_utility"
WITNESS_SHA="837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
ORIGINAL={
    "gate.json":"133ae3e7481c6ed9279aa7e044b8dd1de9dbb690806759383426a73f93268add",
    "identity.json":"b81bd5c636f2ac3b90a466292766f87625926d140d52724b83d50a37813fe8c4",
    "latest-run-status.json":"13c455cc159714489f3569046bc6af45c62878f2f878bcc15819a7282ed0e013",
    "provenance.json":"5fba3ec51094d9d282c3f5c96f9e980ca7671d1aabf3c3d5561874a87bb7874a",
    "calibration.json":"a1009e3dd01b40e09042fb252aeaeac51af10f5d96ead1640bc33679d8be9195",
    "budget.jsonl":"f83b51ef0235ed1751b55ab03e24c2ff3d04431baae05ce9d1db123c4aa652da",
    "causal_minilm/optimizer-steps.jsonl":"7ca6e7fc287f9f1d2d2c2cb4856d5e9fca2ea50f2971184e218d8d8e946f6884",
    "causal_minilm/student.latest.pt":"25a7853169fa0632bdada65613c172490dc644282db4bfa9ea94bd138ff0c147",
}
RUNNER_SHA="9dd61114aa06dc5fd45876329eb4c85679398845c20c2222fc26bf0ebdb31085"
SIGNS=("optimizer_step_calls","semantic_call_count","relation_receipt_present")
ARM="causal_minilm"
COEFFICIENT=0.10037147926393204
OLD_OUTER=31.34299999999348


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def endpoint_verifier():
    file=UTILITY/"analysis"/"verify.py"
    spec=importlib.util.spec_from_file_location("minilm_utility_audit",file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scientific(values):
    return {k:v for k,v in values.items() if k not in ("gpu_memory","synchronized_complete_step_wall_s")}


def metered_budget(journal,gate_sha,status):
    first,last=journal[0],journal[-1]
    need(first["event"]=="launch" and last["event"]=="exit" and last["status"]==status and
         all(x["segment"]==first["segment"] and x["gate_sha256"]==gate_sha for x in journal) and
         last["exceeded_allocation"] is False,"Expected one closed allocation and its exact gate digest.")
    updates=[]
    scores=[]
    for row in journal[1:-1]:
        if row["event"]=="update_attempt":
            need(not scores and row["global_attempt"]==len(updates)+1 and row["arm"]==ARM,
                 "Bad attempt order or unexpected fit after scoring.")
            updates.append(row)
        elif row["event"]=="evaluation_attempt":
            need(row["arm"]==ARM and row["logical_step"]==127,"Unexpected evaluation charge.")
            scores.append(row)
        else:
            raise ValueError(f"Unexpected journal event: {row['event']}")
    elapsed=last["elapsed_seconds"]
    need(type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0 and
         math.isclose(last["total_charged_s"],elapsed,rel_tol=0,abs_tol=.01) and
         len(updates)==last["attempted_updates"] and
         sum(r["owned_targets"] for r in scores)==last["evaluation_target_reserve"],
         "Native wall, scores or attempted-update charges differ.")
    return updates,scores,elapsed,first["pid"]


def observer(path,pid,expected_code,expected_gate):
    body=read(path)
    elapsed=next((body[k] for k in ("outer_process_s","elapsed_process_s","whole_invocation_wall_s","measured_process_wall_s",
                                   "outer_process_wall_s","elapsed_seconds") if k in body),None)
    need(type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0,
         "Supervisor did not report actual elapsed process time.")
    if "native_pid" in body:
        need(body["native_pid"]==pid,"Supervisor and native process IDs disagree.")
    if "gate_sha256" in body:
        need(body["gate_sha256"]==expected_gate,"Supervisor bound a different gate.")
    if "exit_code" in body:
        need(body["exit_code"]==expected_code,"Unexpected actual native process exit code.")
    else:
        need(body["native_exit_status"]==("complete" if expected_code==0 else "failed"),
             "Unexpected actual native process terminal status.")
    keys=("job_active_processes_at_exit","remaining_job_processes")
    for key in keys:
        if key in body:
            need(body[key]==0,"A process remained active at supervisor exit.")
    return elapsed


def old_trace(old,charges,expected):
    need(len(old)==45 and len(charges)==46,"The exact original recorded and charged dose differs.")
    cumulative=0
    for i,row in enumerate(charges,1):
        n=expected[i-1]["owned_targets"]
        need(row["logical_step"]==i and row["expected_owned_targets"]==n,
             "Original charged fit windows differ from the frozen tape.")
        cumulative+=n
        if i<=45:
            prior=old[i-1]
            val=prior["values"]
            need(prior["step"]==prior["charged_global_attempt"]==i and
                 prior["owned_so_far"]==cumulative and val["valid_targets"]==n and val["optimizer_applied"] is True and
                 val["scale_before"]==val["scale_after"]==65536.0,"Archived scientific optimizer prefix differs.")
    need(cumulative==11979 and old[-1]["owned_so_far"]==11723 and old[31]["owned_so_far"]==8365,
         "Original applied or physically presented owner count differs.")


def replay_trace(old,attempts,recovery,canonical,witness):
    need(len(attempts)==len(recovery)<=103 and len(canonical)==127 and canonical[:45]==old,
         "Recovery physical count or immutable original applied prefix differs.")
    expected=32
    nrep=0
    replay_tokens=0
    new=0
    skips=0
    skip_tokens=0
    new_tokens=0
    amp={"scale":65536.0,"growth_factor":2.0,"backoff_factor":.5,"growth_interval":2000,"_growth_tracker":32}
    step46=[]
    for j,(row,charge) in enumerate(zip(recovery,attempts,strict=True),1):
        step=expected+1
        need(skips<8 and nrep+new<95 and 33<=step<=127,
             "An attempt occurred after its aggregate capacity was exhausted.")
        val,d=row["values"],row["diagnostic"]
        tape=witness[step-1]
        n=tape["owned_targets"]
        need(row["logical_cursor_before_attempt"]==expected and row["logical_step"]==charge["logical_step"]==step and
             row["recovery_global_attempt"]==charge["global_attempt"]==j and
             row["batch_sha256"]==tape["batch_sha256"] and
             row["native_physical_presentation_targets"]==charge["expected_owned_targets"]==val["valid_targets"]==n and
             row["use"]==("reconstruct_recorded_prefix" if step<=45 else "advance_retained_tape"),
             "Actual replay moved the tape, repeated an applied index or changed its input identity.")
        before=d["adam_step_counters_before"]
        after=d["adam_step_counters_after"]
        seen=d["amp_found_inf"]
        need(d["semantic_call_count"]==1 and d["relation_receipt_present"] is True and
             d["teacher_detached"] is True and d["student_qkv_has_graph"] is True and
             before==[expected]*76 and len(after)==76 and d["amp_state_before"]==amp and
             val["scale_before"]==amp["scale"] and val["scale_after"]==d["amp_state_after"]["scale"] and
             seen and all(type(x[1]) in (int,float) and math.isfinite(x[1]) and x[1]>=0 for x in seen),
             "Native connected semantics, pre-state or GradScaler counters differ.")
        amp=d["amp_state_after"]
        present=d["outcome"]
        if present=="amp_skip":
            need(step>=46 and val["optimizer_applied"] is False and d["optimizer_step_calls"]==0 and
                 before==after and any(x[1]>0 for x in seen) and val["scale_after"]==.5*val["scale_before"],
                 "An apparent AMP skip cannot be justified as a discarded presentation.")
            if step==46:
                need(d["rng_restored_after_verified_skip"] is True and
                     d["model_sha256_before"]==d["model_sha256_after"] and
                     d["adam_state_sha256_before"]==d["adam_state_sha256_after"],
                     "The step46 skip changed a model, Adam moment or random state.")
            skips+=1
            skip_tokens+=n
        elif present=="applied":
            need(val["optimizer_applied"] is True and d["optimizer_step_calls"]==1 and
                 after==[step]*76 and all(x[1]==0 for x in seen),"Native Adam did not apply the purported scientific update.")
            expected=step
            if step<=45:
                need(row["exact_recorded_scientific_trace_match"] is True and
                     scientific(old[step-1]["values"])==scientific(val),"Reconstructed prefix changed a scientific field.")
                nrep+=1
                replay_tokens+=n
            else:
                final=canonical[step-1]
                need(final["step"]==step and final["physical_recovery_attempt"]==j and final["charged_global_attempt"]==46+j and
                     final["values"]==val and final["owned_so_far"]==11723+new_tokens+n,
                     "Canonical scientific trace includes the wrong native update.")
                new+=1
                new_tokens+=n
        else:
            raise ValueError("Unexpected or missing physical optimizer outcome.")
        if step==46:
            step46.append({"recovery_attempt":j,"outcome":present,"scale_before":val["scale_before"],
                           "scale_after":val["scale_after"],"optimizer_step_calls":d["optimizer_step_calls"],
                           "amp_found_inf":seen})
    need(expected==127 and (nrep,replay_tokens,new,new_tokens)==(13,3358,82,21253) and len(recovery)==95+skips,
         "The original one-trajectory endpoint or physical attempt totals differ.")
    summary={"original_accepted_updates":45,"original_charged_fit_attempts":46,
             "replayed_already_applied_updates":nrep,"replayed_fit_target_presentations":replay_tokens,
             "skipped_recovery_amp_attempts":skips,"skipped_recovery_fit_target_presentations":skip_tokens,
             "new_retained_updates":new,"recovery_optimizer_attempts":len(recovery),
             "physical_optimizer_applications_total":45+nrep+new,"physical_fit_attempts_total":46+len(recovery),
             "physical_fit_target_presentations_total":11979+replay_tokens+new_tokens+skip_tokens}
    return summary,step46


def audit(args):
    original,recovery=args.original,args.recovery
    archived={}
    for name,value in ORIGINAL.items():
        path=original/name
        if path.exists():
            need(sha(path)==value,f"Original sealed bytes differ: {name}")
            archived[name]=value
        else:
            need(name.endswith(".pt") and not args.require_checkpoints,f"Original required data absent: {name}")
    ostatus=read(original/"latest-run-status.json")
    rgate=read(recovery/"gate.json")
    ident=read(recovery/"identity.json")
    final=read(recovery/"latest-run-status.json")
    need(sha(recovery/"gate.json")==args.recovery_gate_sha256==ident["gate_sha256"]==final["gate_sha256"] and
         rgate["status"]=="authorized" and rgate["source_sha256"]["recover.py"]==RUNNER_SHA and
         ident["original_gate_sha256"]==ORIGINAL["gate.json"] and
         ident["original_identity_sha256"]==ORIGINAL["identity.json"] and
         ostatus["status"]=="failed" and final["status"]=="complete" and
         final["continued_updates"]==127 and final["continued_owned_training_targets"]==32976 and
         ident["frozen_device_coefficient"]==final["frozen_coefficient"]==COEFFICIENT and
         final["additional_calibration_anchors"]==0,
         "Outcome, source, lifecycle, coefficient, or approved recovery gate differs.")
    witness_path=UTILITY/"analysis"/"training-witness.json"
    need(sha(witness_path)==WITNESS_SHA,"Frozen fit tape witness differs.")
    witness=read(witness_path)
    v=endpoint_verifier()
    plan=read(UTILITY/"compiled-plan.json")
    dev,_=v.verify_plan(plan,witness)
    need(ident["compiled_plan_sha256"]==v.PLAN_SHA and ident["fit_tape_sha256"]==v.TAPE and
         ident["development_ownership_sha256"]==v.DEV_SHA,"Recovered ownership identities do not match the plan.")
    o_attempts,o_eval,o_time,o_pid=metered_budget(lines(original/"budget.jsonl"),ORIGINAL["gate.json"],"failed")
    attempts,charges,r_time,r_pid=metered_budget(lines(recovery/"budget.jsonl"),args.recovery_gate_sha256,"complete")
    old=lines(original/ARM/"optimizer-steps.jsonl")
    old_trace(old,o_attempts,witness["steps"])
    canonical=lines(recovery/ARM/"optimizer-steps.jsonl")
    summary,diagnostic=replay_trace(old,attempts,lines(recovery/"recovery-attempts.jsonl"),canonical,witness["steps"])
    need(not o_eval and [(c["doc_id"],c["owned_targets"]) for c in charges]==
         [(d["document_id"],d["owned_targets"]) for d in dev] and
         final["optimizer_and_token_accounting"]==summary,"Charged article or physical recovery summary differs.")
    o_outer=observer(args.original_supervisor,o_pid,1,ORIGINAL["gate.json"])
    r_outer=observer(args.recovery_supervisor,r_pid,0,args.recovery_gate_sha256)
    need(math.isclose(o_outer,OLD_OUTER,rel_tol=0,abs_tol=1e-8) and o_time<=o_outer and r_time<=r_outer<=600 and
         r_outer+o_outer<=1800,"Actual outer process charge or cap differs.")
    final_arm=read(recovery/ARM/"complete.json")
    endpoint=read(recovery/ARM/"endpoint-0127.json")
    need(final_arm==final["arm"] and final_arm["endpoints"]==[endpoint] and
         final_arm["applied_updates"]==127 and final_arm["owned_training_targets"]==32976,
         "Terminal recovered MiniLM arm and endpoint differ.")
    _,score=v.verify_endpoint(endpoint,ARM,dev,v.DEV_SHA)
    article_dir=recovery/ARM/"dev-step-0127"
    sidecars=sorted(article_dir.glob("article-*.json"))
    need([p.name for p in sidecars]==[f"article-{i:02d}.json" for i in range(28)] and
         all(read(path)==row for path,row in zip(sidecars,endpoint["articles"],strict=True)),
         "Recovered article sidecar bytes are incomplete or out of order.")
    checkpoints={}
    step45=read(recovery/"restored-step45.json")
    need(step45["owned_targets"]==11723 and step45["adam_step_counters"]==[45]*76 and
         step45["amp_state"]["scale"]==65536 and step45["amp_state"]["_growth_tracker"]==45,
         "Trace-reconstructed anchor states or counts differ.")
    for name,want in (("reconstructed-step-0045.pt",step45["checkpoint_sha256"]),("student.latest.pt",final_arm["checkpoint_sha256"])):
        file=recovery/ARM/name
        if file.exists():
            need(sha(file)==want,f"Recovery checkpoint bytes differ: {name}")
        else:
            need(not args.require_checkpoints,f"Missing checkout binary: {name}")
        checkpoints[name]={"declared_sha256":want,"byte_hash_verified":file.exists()}
    return {"status":"verified_native_receipts","scientific_updates":127,"scientific_training_targets":32976,
            "recovered_step46_events":diagnostic,"physical_accounting":summary,"development":score,
            "whole_outer_wall_s":{"original":o_outer,"recovery":r_outer,"combined_minilm":o_outer+r_outer,
                "wave_through_recovery":rgate["limits"]["campaign_prior_gpu_s"]+r_outer},
            "native_journal_charged_wall_s":{"original":o_time,"recovery":r_time},"checkpoint_archive_checks":checkpoints,
            "original_checkpoint_byte_hash_verified":f"{ARM}/student.latest.pt" in archived,
            "original_gate_sha256":ORIGINAL["gate.json"],"recovery_gate_sha256":args.recovery_gate_sha256,
            "fit_tape_sha256":v.TAPE,"development_ownership_sha256":v.DEV_SHA,"measurement_scope":"one continued seed",
            "original_failed_attempt_instrumentation":"source deduction; no original actual scaler values",
            "recovery_prefix_scope":"scientific traces matched; no original step45 archive existed"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("original","recovery","original-supervisor","recovery-supervisor"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--recovery-gate-sha256",required=True)
    p.add_argument("--require-checkpoints",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.output and any(args.output.resolve().is_relative_to(path.resolve()) for path in (args.original,args.recovery)):
        p.error("Write any audit outside both sealed native sources.")
    report=json.dumps(audit(args),indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as handle:
            handle.write(report)
    else:
        print(report,end="")


if __name__=="__main__":
    main()
