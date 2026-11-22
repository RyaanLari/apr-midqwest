"""Restore and meter one native suffix from the common ordinary-KD state."""

import math
import statistics
import time

PREFIX_STEP=127
PREFIX_TARGETS=32976
FINAL_STEP=254
NEW_TARGETS=32779
TOTAL_TARGETS=65755


def need(ok,message):
    if not ok:
        raise ValueError(message)


def capacity(applied,physical,skips):
    need(0<=applied<=127 and 0<=skips<=4 and physical==applied+skips,
         "Inconsistent applied, skipped, or physical suffix dose.")
    if applied==127:
        need(skips<4,"A terminal applied step cannot follow the fourth recorded skip.")
        return False
    need(physical<131 and skips<4,"Per-arm precharge or verified AMP skip cap reached.")
    return True


def check_dose(base,tape,batches,expected):
    need(len(tape)==len(batches)==254 and len(expected)==127,"Full registered continuation tape missing.")
    for step,row in enumerate(expected,128):
        need(row["step"]==step and row["batch_sha256"]==base.digest(tape[step-1]) and
             row["owned_targets"]==sum(w.owned for w in batches[step-1]),"Suffix cursor, tokens, or mask changed.")
    need(sum(w.owned for batch in batches[:127] for w in batch)==PREFIX_TARGETS and
         sum(row["owned_targets"] for row in expected)==NEW_TARGETS,"Wrong suffix/prefix training denominator.")


def restore_arm(args,util,helper,base,observer,verify,plan,bundle,directory):
    from qrkd.training_io import read_checkpoint
    torch=base.torch
    reg,_,_,cfg,device,*_=bundle
    payload=read_checkpoint(args.checkpoint)
    need(payload["step"]==PREFIX_STEP and payload["owned"]==PREFIX_TARGETS,
         "Original optimizer and student must start at exactly the warm prefix.")
    student=base.initialized_student(reg["study_id"],plan["seed"],cfg,device).train()
    need(base.model_digest(student)==util.EXPECTED_INIT,"Student architecture or original seed differs.")
    student.load_state_dict(payload["student"],strict=True)
    optimizer=torch.optim.AdamW(student.parameters(),**base.ADAMW)
    optimizer.load_state_dict(payload["optimizer"])
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    scaler.load_state_dict(payload["amp"])
    armed=next(student.parameters()).device
    saved_rng=(payload["cpu_rng"],payload["cuda_rng"])
    observer.restore_rng(torch,armed,saved_rng)
    actual_rng=observer.rng_state(torch,armed)
    need(all(torch.equal(a,b) for a,b in zip(actual_rng,saved_rng,strict=True)), "Original CPU/CUDA RNG did not restore.")
    del payload
    receipt=verify.verify_initial_state(args.checkpoint,student,optimizer,scaler,*actual_rng)
    helper.write_json(directory/"restore.json",receipt)
    need(observer.rng_hashes(observer.rng_state(torch,armed))==observer.rng_hashes(actual_rng),
         "A post-restore probe unexpectedly consumed the registered RNG.")
    return student,optimizer,scaler,receipt


def observed_step(base,native,obs,teacher,student,optimizer,scaler,batch,pad,registration,trial,expected):
    torch=base.torch
    device=next(student.parameters()).device
    torch.cuda.synchronize(device)
    baseline={"allocated":torch.cuda.memory_allocated(device),"reserved":torch.cuda.memory_reserved(device)}
    torch.cuda.reset_peak_memory_stats(device)
    counters_and_versions=obs.signature(torch,student,optimizer)
    scale_before=scaler.state_dict().copy()
    rng_before=obs.rng_state(torch,device)
    t0=time.perf_counter()
    with obs.observe_scaler(scaler,optimizer,student,-1) as signal:
        values=native.train_update(teacher,student,optimizer,scaler,batch,pad,registration["native_training"]["language"],
                                   registration["losses"],trial,{})
    torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-t0
    peak={"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)}
    after=obs.signature(torch,student,optimizer)
    scale_after=scaler.state_dict().copy()
    relation=values["relation"]
    needs_relation=trial.relation_coefficient==4
    need((relation is not None)==needs_relation and values["valid_targets"]==expected["owned_targets"] and
         all(p.grad is None for p in teacher.parameters()),"Changed masked ordinary loss or teacher/relationship route.")
    if needs_relation:
        signature={k:relation[k] for k in ("keys","pairs","triples")}
        need(base.digest(signature)==expected["relation_sha256"] and len(relation["pairs"])==expected["pair_occurrences"],
             "Live suffix sparse relation support differs.")
    inf=signal["amp_found_inf"]
    calls=signal["optimizer_step_calls"]
    cursor=expected["step"]-1
    need(bool(inf) and values["scale_before"]==scale_before["scale"] and values["scale_after"]==scale_after["scale"]
         and set(counters_and_versions[0])=={cursor},"Native AMP or historical Adam cursor differs.")
    applied=values["optimizer_applied"]
    if applied:
        need(calls==1 and set(after[0])=={cursor+1} and all(x==0 for _,x in inf),
             "Native applied flag did not advance Adam exactly once.")
    else:
        need(calls==0 and counters_and_versions==after and any(x>0 for _,x in inf)
             and scale_after["scale"]==scale_before["scale"]*scale_before["backoff_factor"]<scale_before["scale"],
             "Unverified optimizer skip cannot be repeated.")
        obs.restore_rng(torch,device,rng_before)
        need(obs.rng_hashes(obs.rng_state(torch,device))==obs.rng_hashes(rng_before),
             "Restored RNG must equal the same cursor's pre-step state.")
    return values,{"outcome":"applied" if applied else "amp_skip","optimizer_step_calls":calls,
                   "amp_found_inf":inf,"amp_before":scale_before,"amp_after":scale_after,
                   "adam_step_before":cursor,"adam_step_after":min(after[0]),"rng_restored_after_skip":not applied,
                   "synchronized_native_step_s":elapsed,"allocator_baseline_bytes":baseline,"allocator_peak_bytes":peak}


def fit_arm(args,util,helper,base,native,obs,verify,budget,plan,bundle,expected,arm,trial,prior_restore,run_identity):
    from qrkd.training_io import atomic_save
    torch=base.torch
    reg,execution,teacher,cfg,device,batches,*_=bundle
    start=time.perf_counter()
    directory=args.output/arm
    directory.mkdir(exist_ok=False)
    budget.guard()
    student,optimizer,scaler,restored=restore_arm(args,util,helper,base,obs,verify,plan,bundle,directory)
    if prior_restore is not None:
        need(restored==prior_restore,"The two original restores are not identical.")
    restore_s=time.perf_counter()-start
    step,owned,physical,skips=PREFIX_STEP,PREFIX_TARGETS,0,0
    applied_edges=0
    journal=[]
    checkpoint=directory/"student.latest.pt"
    saved=None
    prearm_total=budget.attempts
    prearm_score=budget.eval_attempted
    def save():
        nonlocal saved
        cpu,cuda=obs.rng_state(torch,device)
        atomic_save(checkpoint,{"identity":{"run":run_identity,"arm":arm,"restore":restored["restore_sha256"]},
            "step":step,"owned":owned,"physical_suffix_attempts":physical,"verified_amp_skips":skips,
            "student":student.state_dict(),"optimizer":optimizer.state_dict(),"amp":scaler.state_dict(),
            "cpu_rng":cpu,"cuda_rng":cuda})
        saved=(step,physical)
    try:
        while capacity(step-PREFIX_STEP,physical,skips):
            row=expected[step-PREFIX_STEP]
            charged=budget.update(arm,step+1,row["owned_targets"])
            physical+=1
            values,observation=observed_step(base,native,obs,teacher,student,optimizer,scaler,batches[step],
                                               cfg.eos_token_id,reg,trial,row)
            event={"logical_step":step+1,"charged_global_attempt":charged,"physical_attempt_arm":physical,
                   "batch_sha256":row["batch_sha256"],"owned_targets":row["owned_targets"],
                   "values":values,"observation":observation}
            util.append(directory/"fit-attempts.jsonl",event)
            journal.append(event)
            if observation["outcome"]=="applied":
                step+=1
                owned+=row["owned_targets"]
                if values["relation"] is not None:
                    applied_edges+=len(values["relation"]["pairs"])
            else:
                skips+=1
            if observation["outcome"]=="amp_skip" or (step-PREFIX_STEP)%execution["checkpoint_every_fixed_trial_updates"]==0:
                save()
    except util.Paused:
        if saved!=(step,physical):
            save()
        raise
    if saved!=(step,physical):
        save()
    need((step,owned,physical)==(FINAL_STEP,TOTAL_TARGETS,127+skips)
         and physical==budget.attempts-prearm_total and owned-PREFIX_TARGETS==NEW_TARGETS and
         applied_edges==(sum(row["pair_occurrences"] for row in expected) if trial.relation_coefficient else 0),
         "Final suffix dose, physical attempts, or relation episodes differ.")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    scoring_start=time.perf_counter()
    evaluated=util.evaluate_articles(args,helper,base,native,budget,plan,bundle,arm,FINAL_STEP,student,directory)
    torch.cuda.synchronize(device)
    scoring_wall=time.perf_counter()-scoring_start
    scoring_memory={"allocated":torch.cuda.max_memory_allocated(device),"reserved":torch.cuda.max_memory_reserved(device)}
    need(evaluated["owned_targets"]==budget.eval_attempted-prearm_score==118080,
         "Only the registered final 254 endpoint may be evaluated once.")
    seconds=[r["observation"]["synchronized_native_step_s"] for r in journal]
    receipt={"arm":arm,"source_step":PREFIX_STEP,"source_owned_targets":PREFIX_TARGETS,
             "source_restore_sha256":restored["restore_sha256"],"relation_coefficient":trial.relation_coefficient,
             "applied_suffix_steps":step-PREFIX_STEP,"owned_suffix_targets":owned-PREFIX_TARGETS,
             "cumulative_step":step,"cumulative_owned_targets":owned,"physical_suffix_attempts":physical,"verified_amp_skips":skips,
             "physical_fit_target_presentations":sum(r["owned_targets"] for r in journal),"native_sparse_occurrences":applied_edges,
             "checkpoint_sha256":util.sha(checkpoint),"checkpoint_bytes":checkpoint.stat().st_size,
             "student_tensor_sha256":base.model_digest(student),"endpoint":evaluated,"restore_wall_s":restore_s,
             "synchronized_fit_wall_s_sum":math.fsum(seconds),"synchronized_fit_wall_s_median":statistics.median(seconds),
             "synchronized_article_wall_s_sum":math.fsum(r["elapsed_wall_s"] for r in evaluated["articles"]),
             "whole_scoring_wall_s":scoring_wall,"scoring_peak_gpu_bytes":scoring_memory,
             "whole_arm_wall_s":time.perf_counter()-start,"peak_gpu_memory_bytes":
             {k:max(x["observation"]["allocator_peak_bytes"][k] for x in journal) for k in ("allocated","reserved")}}
    helper.write_json(directory/"complete.json",receipt)
    return receipt,restored
