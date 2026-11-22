"""Reconstruct the original W2-MINILM1 checkpoint suffix and resume one signed fit."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import amp_observer as observed

EXECUTION="W2-MINILM1-RECOVERY-R1"
ARM="causal_minilm"
PLAN="54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
OLD_OUTER=31.34299999999348
OLD_CHARGED=46
OLD_APPLIED=45
OLD_OWNED=11723
OLD_PRESENTATIONS=11979
CHECKPOINT_STEP=32
CHECKPOINT_OWNED=8365
CHECKPOINT_MODEL="43833ffcfd8ce12b9c664d2e83674d0803520095fbfe11ea45096c60fea765d2"
CHECKPOINT_RNG={"cpu":"b408c93d5b9120c78ccc45f076a68d06c7067e33c79a5dcdec8159a50e62ff6a",
                "cuda":"c74802ca61ae67548d698bb2bf9ecacb52d8eeca38ba320d88f8ea3e279b7753"}
CHECKPOINT_AMP={"scale":65536.0,"growth_factor":2.0,"backoff_factor":.5,"growth_interval":2000,"_growth_tracker":32}
ANCHOR_COEFFICIENT=.10037147926393204
PARENT_FAILURE="c2edd37a160f05909b970d2bff47b2879f94a0b3"
REVIEW_CONTRACT="6f1daeb7bc4419eccc82d6c96958aaf59c8d0b08"
COORDINATOR_CONTRACT="45275d771f176709fdec5cd0df7e2bf32154be38a0230c5620b45ffc576eebbe"
ORIGINAL_SOURCE={
    "run_minilm.py":"9ba5dd9f12d2f22e92c5a1d150334caf3c26061400a4121d3ad80f68998e173d",
    "adapter.py":"0be99176a41061659512e4884c469fdf9cabfaff0b47e4514eb6fc5d1005097c",
}
ORIGINAL={
    "gate.json":"133ae3e7481c6ed9279aa7e044b8dd1de9dbb690806759383426a73f93268add",
    "identity.json":"b81bd5c636f2ac3b90a466292766f87625926d140d52724b83d50a37813fe8c4",
    "latest-run-status.json":"13c455cc159714489f3569046bc6af45c62878f2f878bcc15819a7282ed0e013",
    "provenance.json":"5fba3ec51094d9d282c3f5c96f9e980ca7671d1aabf3c3d5561874a87bb7874a",
    "calibration.json":"a1009e3dd01b40e09042fb252aeaeac51af10f5d96ead1640bc33679d8be9195",
    "budget.jsonl":"f83b51ef0235ed1751b55ab03e24c2ff3d04431baae05ce9d1db123c4aa652da",
    f"{ARM}/optimizer-steps.jsonl":"7ca6e7fc287f9f1d2d2c2cb4856d5e9fca2ea50f2971184e218d8d8e946f6884",
    f"{ARM}/student.latest.pt":"25a7853169fa0632bdada65613c172490dc644282db4bfa9ea94bd138ff0c147",
}


def need(ok, problem):
    if not ok:
        raise ValueError(problem)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def original_module(root):
    for name, expected in ORIGINAL_SOURCE.items():
        need(sha(root/name)==expected,f"Original MiniLM module differs: {name}")
    sys.path.insert(0,str(root))
    spec=importlib.util.spec_from_file_location("minilm_preserved_source",root/"run_minilm.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(Path(module.adapter.__file__).resolve()==(root/"adapter.py").resolve(),"Original adapter file import differs.")
    return module


def verify_original(root, util):
    for name,digest in ORIGINAL.items():
        need(sha(root/name)==digest,f"Original immutable artifact differs: {name}")
    identity=read(root/"identity.json")
    gate=read(root/"gate.json")
    failed=read(root/"latest-run-status.json")
    cal=read(root/"calibration.json")
    journal, history=[util.records(root/name) for name in ("budget.jsonl",f"{ARM}/optimizer-steps.jsonl")]
    need(failed["status"]=="failed" and failed["gate_sha256"]==identity["gate_sha256"]==ORIGINAL["gate.json"] and
         identity["prior_utility_plan_sha256"]==PLAN and identity["student_initialization_sha256"]==util.EXPECTED_INIT and
         identity["teacher_tensor_sha256"]==util.EXPECTED_TEACHER_CUDA and
         identity["fit_tape_sha256"]==TAPE and identity["development_ownership_sha256"]==OWNERS and
         cal["coefficient"]==identity["coefficient"]==ANCHOR_COEFFICIENT and
         len(cal["anchors"])==4 and cal["optimizer_updates"]==cal["development_scored"]==0,
         "Saved original scientific and fit-only calibration identities differ.")
    charges=[entry for entry in journal if entry["event"]=="update_attempt"]
    need(journal[-1]["event"]=="exit" and journal[-1]["status"]=="failed" and journal[-1]["evaluation_target_reserve"]==0 and
         len(charges)==OLD_CHARGED and [r["logical_step"] for r in charges]==list(range(1,OLD_CHARGED+1)) and
         sum(r["expected_owned_targets"] for r in charges)==OLD_PRESENTATIONS and
         len(history)==OLD_APPLIED and [r["step"] for r in history]==list(range(1,OLD_APPLIED+1)) and
         history[-1]["owned_so_far"]==OLD_OWNED and history[CHECKPOINT_STEP-1]["owned_so_far"]==CHECKPOINT_OWNED and
         all(r["values"]["scale_before"]==r["values"]["scale_after"]==65536 and r["values"]["optimizer_applied"] is True
             for r in history) and charges[-1]["expected_owned_targets"]==256,
         "Original fit charges, recorded applied prefix or AMP transitions differ.")
    return identity,gate,cal,journal,history


def check_gate(args,util,helper):
    signature=sha(args.gate)
    gate=read(args.gate)
    need(signature==args.gate_sha256 and gate["schema"]=="W2-MINILM1-recovery-gate-v1" and
         gate["status"]=="authorized" and gate["execution_id"]==EXECUTION and
         gate["parent_failure_commit"]==PARENT_FAILURE and gate["review_protocol_commit"]==REVIEW_CONTRACT and
         gate["recovery_contract_sha256"]==sha(args.protocol)==COORDINATOR_CONTRACT and
         gate["original_sha256"]==ORIGINAL and gate["original_outer_wall_s"]==OLD_OUTER and
         gate["registered_utility_plan_sha256"]==PLAN and gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT and
         gate["paid_compute"] is False and gate["protected_lanes"] is False,
         "Exact original study and positive isolated recovery approval required.")
    here=Path(__file__).resolve().parent
    need(gate["source_sha256"]=={k:sha(here/k) for k in ("recover.py","amp_observer.py")},
         "Approved recovery source files differ.")
    review=gate["independent_review"]
    need(review["decision"]=="accepted_checkpoint_replay_and_amp_trace" and review["reviewer"] and review["commit"] and
         sha(args.independent_review)==review["file_sha256"],"Independent recovery review artifact differs.")
    owner=gate["owner"]
    env=os.environ.get("CODEX_THREAD_ID")
    need(owner["native_thread_id"]==args.owner_id and (not env or env==args.owner_id) and
         owner["machine_node_sha256"]==util.machine_fingerprint() and gate["logical_cpu"]==args.cpu_core==4 and
         args.output.name==EXECUTION and gate["approved_output_path_sha256"]==util.output_fingerprint(args.output) and
         gate["owner_custody_ref"] and owner["gpu"]["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU",
         "Actual recovery owner, GPU, CPU4 or dedicated path differs.")
    lim=gate["limits"]
    need(type(lim["max_utility_updates"]) is int and lim["max_utility_updates"]==103 and
         lim["max_logical_overflow_retries"]==3 and lim["max_evaluation_targets"]==118080 and
         all(type(lim[k]) in (int,float) and math.isfinite(lim[k]) and lim[k]>=0 for k in
             ("max_utility_wall_s","reserve_drain_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s")) and
         30<=lim["reserve_drain_s"]<=120 and lim["reserve_drain_s"]<lim["max_utility_wall_s"]<=600 and
         lim["max_utility_wall_s"]+OLD_OUTER<=1800 and
         lim["initial_pilot_prior_gpu_s"]>=280.8162273999769 and
         lim["initial_pilot_prior_gpu_s"]<=lim["campaign_prior_gpu_s"] and
         lim["initial_pilot_prior_gpu_s"]+lim["max_utility_wall_s"]<=3600 and
         lim["campaign_prior_gpu_s"]+lim["max_utility_wall_s"]<=14400,
         "Recovery exceeds the authorized physical-operation or wall limits.")
    return gate,signature


def materialize(args,mini,util,helper,original_identity,original_gate,successor_gate):
    verified=helper.verify_inputs(args)
    need(original_gate["owner"]==successor_gate["owner"],"The original physical owner cannot change during recovery.")
    gpu=util.verify_physical_gpu(args,helper,successor_gate)
    need(sha(args.objective)==original_gate["source_sha256"]["objective.py"]==mini.OBJECTIVE,
         "Original objective source bytes differ.")
    objective=mini.module(args.objective,"preserved_minilm_objective_for_recovery")
    base,native,runtime,plan,bundle=mini.prepare(args,util,helper,objective,gpu)
    runtime.pop("gpu")
    runtime.pop("pid",None)
    need(runtime==original_identity["runtime"] and util.digest(plan)==PLAN and
         base.model_digest(bundle[2])==util.EXPECTED_TEACHER_CUDA and
         plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"]==TAPE and
         plan["development"]["ownership_sha256"]==OWNERS,"Original physical numerical runtime or model policy differs.")
    return objective,base,native,verified,plan,bundle


def check_operation_capacity(recorded):
    """Stop before another presentation once either admitted outcome cap is full."""
    outcomes=[row["diagnostic"]["outcome"] for row in recorded]
    need(all(state in ("applied","amp_skip") for state in outcomes),"Unclassified prior recovery attempt.")
    need(outcomes.count("applied")<95 and outcomes.count("amp_skip")<8,
         "Recovered physical applications or verified AMP skips reached the signed cumulative cap.")


def train(args,mini,util,helper,objective,base,native,plan,bundle,budget,origin_identity,history):
    from qrkd.training_io import atomic_save,read_checkpoint
    torch=base.torch
    reg,_,teacher,cfg,device,batches,tape,_,slots=bundle
    root=args.output/ARM
    root.mkdir(exist_ok=True)
    new_checkpoint=root/"student.latest.pt"
    step45_checkpoint=root/"reconstructed-step-0045.pt"
    log=args.output/"recovery-attempts.jsonl"
    final_log=root/"optimizer-steps.jsonl"
    terminal=root/"complete.json"
    if terminal.exists():
        return read(terminal)
    student=base.initialized_student(reg["study_id"],util.SEED,cfg,device)
    need(base.model_digest(student)==util.EXPECTED_INIT,"The restored actor initialization differs.")
    trial=replace(slots["ordinary_kd"],family="causal_minilmv2_style",relation_coefficient=ANCHOR_COEFFICIENT)
    identity={"execution":util.digest(origin_identity),"arm":ARM,"initialization_sha256":util.EXPECTED_INIT,"trial":asdict(trial)}
    opt=torch.optim.AdamW(student.parameters(),**base.ADAMW)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    state=read_checkpoint(new_checkpoint if new_checkpoint.exists() else args.original_dir/ARM/"student.latest.pt")
    need(state["identity"]==identity,"The original checkpoint method or identity differs.")
    cursor,owned=state["step"],state["owned"]
    restored_from_original=not new_checkpoint.exists()
    saved_attempts=state.get("recovery_attempts",0)
    recorded=util.records(log)
    need(len(recorded)==budget.attempts==saved_attempts and
         owned==sum(w.owned for b in batches[:cursor] for w in b),
         "An attempted update is missing from the sealed checkpoint and cannot be freely replayed.")
    if restored_from_original:
        need(cursor==CHECKPOINT_STEP and owned==CHECKPOINT_OWNED and state["amp"]==CHECKPOINT_AMP and
             observed.rng_hashes((state["cpu_rng"],state["cuda_rng"]))==CHECKPOINT_RNG,
             "Original persisted step, owned tokens, AMP or RNG differs.")
    else:
        need(state["recovery_gate_sha256"]==budget.gate_sha,"The recovery checkpoint is bound to a different grant.")
    student.load_state_dict(state["student"])
    opt.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["amp"])
    observed.restore_rng(torch,device,(state["cpu_rng"],state["cuda_rng"]))
    del state
    need(observed.signature(torch,student,opt)[0]==[cursor]*len(list(student.parameters())),
         "Restored full Adam step counts do not equal the durable logical position.")
    if restored_from_original:
        restored_model=base.model_digest(student)
        need(restored_model==CHECKPOINT_MODEL and observed.rng_hashes(observed.rng_state(torch,device))==CHECKPOINT_RNG,
             "Restored live model/RNG differs from independent peer checkpoint identification.")
    if not (args.output/"restored-anchor.json").exists():
        helper.write_json(args.output/"restored-anchor.json",{"step":cursor,"owned_targets":owned,
            "original_checkpoint_sha256":ORIGINAL[f"{ARM}/student.latest.pt"],"model_sha256":base.model_digest(student),
            "adam_state_sha256":observed.optimizer_sha(torch,opt),"amp_state":scaler.state_dict(),
            "adam_step_counters":observed.signature(torch,student,opt)[0],
            "rng_sha256":observed.rng_hashes(observed.rng_state(torch,device))})
    if not final_log.exists():
        for row in history:
            util.append(final_log,row)
    recovered_final=util.records(final_log)
    need([r["step"] for r in recovered_final]==list(range(1,max(OLD_APPLIED,cursor)+1)) and recovered_final[:45]==history,
         "Canonical applied trace differs from the original prefix or restored position.")

    def save(target=new_checkpoint):
        cpu,cuda=observed.rng_state(torch,device)
        atomic_save(target,{"identity":identity,"step":cursor,"owned":owned,"student":student.state_dict(),
                            "optimizer":opt.state_dict(),"amp":scaler.state_dict(),"cpu_rng":cpu,"cuda_rng":cuda,
                            "recovery_attempts":budget.attempts,"recovery_gate_sha256":budget.gate_sha})

    try:
        while cursor<127:
            check_operation_capacity(recorded)
            step=cursor+1
            batch=batches[cursor]
            targets=sum(w.owned for w in batch)
            historical=step<=OLD_APPLIED
            attempts_here=[r for r in recorded if r["logical_step"]==step]
            need(len(attempts_here)<=budget.limits["max_logical_overflow_retries"],
                 "Repeated native AMP overflow reached its signed per-position limit.")
            attempt=budget.update(ARM,step,targets)
            begin=time.perf_counter()
            values,signals=observed.monitored_native(base,native,mini.adapter,objective,teacher,student,opt,scaler,
                                                     batch,cfg.eos_token_id,reg,trial,step)
            row={"logical_step":step,"recovery_global_attempt":attempt,"native_physical_presentation_targets":targets,
                 "use":"reconstruct_recorded_prefix" if historical else "advance_retained_tape",
                 "batch_sha256":base.digest(tape[cursor]),"duration_wall_s":time.perf_counter()-begin,
                 "logical_cursor_before_attempt":cursor,"values":values,"diagnostic":signals}
            if historical:
                old=history[cursor]
                row["exact_recorded_scientific_trace_match"]=(util.digest(observed.scientific(values))==
                                                             util.digest(observed.scientific(old["values"])))
            recorded.append(row)
            util.append(log,row)
            if historical:
                need(signals["outcome"]=="applied" and row["exact_recorded_scientific_trace_match"],
                     f"Historical step {step} did not reproduce the exact original scientific trace.")
            if signals["outcome"]=="amp_skip":
                save()
                continue
            cursor+=1
            owned+=targets
            if not historical:
                util.append(final_log,{"step":step,"charged_global_attempt":OLD_CHARGED+attempt,
                                       "owned_so_far":owned,"wall_s":row["duration_wall_s"],"values":values,
                                       "physical_recovery_attempt":attempt})
            if cursor==45:
                need(owned==OLD_OWNED,"Reconstructed transition to step45 has the wrong owned dose.")
                save(step45_checkpoint)
                helper.write_json(args.output/"restored-step45.json",{"checkpoint_sha256":sha(step45_checkpoint),
                    "owned_targets":owned,"model_sha256":base.model_digest(student),
                    "adam_state_sha256":observed.optimizer_sha(torch,opt),
                    "rng_sha256":observed.rng_hashes(observed.rng_state(torch,device)),
                    "amp_state":scaler.state_dict(),"adam_step_counters":observed.signature(torch,student,opt)[0],
                    "scope":"trace-reconstructed state; original step45 archive was absent"})
            if cursor%16==0 or cursor in (45,46,127):
                save()
    except util.Paused:
        save()
        raise
    need(cursor==127 and owned==32976,"Exact one-trajectory training endpoint was not reached.")
    endpoint=root/"endpoint-0127.json"
    score=read(endpoint) if endpoint.exists() else util.evaluate_articles(
        args,helper,base,native,budget,plan,bundle,ARM,127,student,root)
    need(score["owned_targets"]==budget.eval_attempted==118080 and base.model_digest(teacher)==util.EXPECTED_TEACHER_CUDA,
         "Final scorer/owner or teacher mismatch.")
    terminal_row={"arm":ARM,"applied_updates":127,"owned_training_targets":32976,
                  "initialization_sha256":util.EXPECTED_INIT,"checkpoint_sha256":sha(new_checkpoint),
                  "student_tensor_sha256":base.model_digest(student),"endpoints":[score]}
    helper.write_json(terminal,terminal_row)
    return terminal_row


def totals(rows):
    rebuild=[r for r in rows if r["use"]=="reconstruct_recorded_prefix"]
    skipped=[r for r in rows if r["diagnostic"]["outcome"]=="amp_skip"]
    recovered=[r for r in rows if r["use"]=="advance_retained_tape" and r["diagnostic"]["outcome"]=="applied"]
    return {"original_accepted_updates":45,"original_charged_fit_attempts":46,
            "replayed_already_applied_updates":len(rebuild),"replayed_fit_target_presentations":sum(
                r["native_physical_presentation_targets"] for r in rebuild),
            "skipped_recovery_amp_attempts":len(skipped),"skipped_recovery_fit_target_presentations":sum(
                r["native_physical_presentation_targets"] for r in skipped),
            "new_retained_updates":len(recovered),"recovery_optimizer_attempts":len(rows),
            "physical_optimizer_applications_total":45+len(rebuild)+len(recovered),
            "physical_fit_attempts_total":46+len(rows),"physical_fit_target_presentations_total":OLD_PRESENTATIONS+sum(
                r["native_physical_presentation_targets"] for r in rows)}


def execute(args,mini,util,helper,gate,gate_sha):
    start=time.monotonic()
    root=args.output
    passport=root/"gate.json"
    if passport.exists():
        need(sha(passport)==gate_sha,"A different grant owns the continuation.")
    else:
        with passport.open("xb") as handle:
            handle.write(args.gate.read_bytes())
    result={"status":"failed"}
    budget=None
    try:
        budget=util.Budget(root/"budget.jsonl",gate_sha,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        origin,origin_gate,cal,old_journal,history=verify_original(args.original_dir,util)
        objective,base,native,verified,plan,bundle=materialize(args,mini,util,helper,origin,origin_gate,gate)
        if not (root/"identity.json").exists():
            helper.write_json(root/"identity.json",{"execution_id":EXECUTION,"gate_sha256":gate_sha,
                "original_identity_sha256":ORIGINAL["identity.json"],"original_gate_sha256":ORIGINAL["gate.json"],
                "native_commit":helper.BASE,"compiled_plan_sha256":PLAN,"fit_tape_sha256":TAPE,
                "development_ownership_sha256":OWNERS,"device":origin["device"],"runtime":origin["runtime"],
                "frozen_device_coefficient":cal["coefficient"]})
            helper.write_json(root/"provenance.json",{"source":verified,"argv":[sys.executable,*sys.argv],
                "original_outer_wall_s":OLD_OUTER,"original_native_budget_closure":old_journal[-1]})
        budget.guard()
        arm=train(args,mini,util,helper,objective,base,native,plan,bundle,budget,origin,history)
        summary=totals(util.records(root/"recovery-attempts.jsonl"))
        need(summary["replayed_already_applied_updates"]==13 and summary["new_retained_updates"]==82 and
             summary["recovery_optimizer_attempts"]==budget.attempts and
             summary["replayed_fit_target_presentations"]==3358,"Reconstructed/advanced physical updates disagree.")
        result={"status":"complete","arm":arm,"scientific_trajectory_scope":"one trace-validated continued MiniLM arm",
                "continued_updates":127,"continued_owned_training_targets":32976,"frozen_coefficient":ANCHOR_COEFFICIENT,
                "additional_calibration_anchors":0,"optimizer_and_token_accounting":summary}
    except util.Paused as error:
        result={"status":"paused","reason":str(error)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"])
        result.update(execution_id=EXECUTION,gate_sha256=gate_sha,whole_invocation_wall_s=time.monotonic()-start,
                      finished_utc=util.utc(),pid=os.getpid())
        helper.write_json(root/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(root)}),flush=True)
    return int(result["status"]=="failed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base-root","input-root","utility-root","efficiency-runner","minilm-root","objective","validation-projection",
                "original-dir","output","gate","protocol","independent-review","stop-file"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--gate-sha256",required=True)
    parser.add_argument("--owner-id",required=True)
    parser.add_argument("--cpu-core",type=int,default=4)
    parser.add_argument("--device-policy",choices=("rtx4070-laptop",),default="rtx4070-laptop")
    parser.add_argument("--segment-minutes",type=float,default=10)
    args=parser.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):
            setattr(args,key,value.resolve())
    if not 0<args.segment_minutes<=10 or args.output.is_relative_to(args.original_dir) or args.original_dir.is_relative_to(args.output):
        parser.error("Recovery requires a separate directory and a segment at most ten minutes.")
    mini=original_module(args.minilm_root)
    util=mini.utility_helpers(args.utility_root)
    helper=util.load_efficiency(args.efficiency_runner)
    gate,gate_sha=check_gate(args,util,helper)
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(util.lock(args.output.parent/".eff-family-remote-gpu.lock"))
        stack.enter_context(util.lock(args.output/".recovery-writer.lock"))
        latest=args.output/"latest-run-status.json"
        if latest.exists() and read(latest)["status"]=="complete":
            need(read(latest)["gate_sha256"]==gate_sha,"A different grant completed the existing continuation.")
            print("The original MiniLM fit is already recovered.")
            return 0
        return execute(args,mini,util,helper,gate,gate_sha)


if __name__=="__main__":
    raise SystemExit(main())
