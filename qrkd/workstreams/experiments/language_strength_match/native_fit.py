"""One unchanged native sparse-R1 fit with charged, cursor-safe AMP attempts."""

import math
import statistics
import time


def need(ok, message):
    if not ok:
        raise ValueError(message)


def capacity(applied, physical, skips):
    need(0 <= applied <= 127 and physical == applied + skips and 0 <= skips <= 4,
         "Physical/scientific attempt history differs.")
    if applied == 127:
        need(skips < 4, "An applied terminal cannot follow the fourth recorded AMP skip.")
        return False
    need(skips < 4 and physical < 131, "The fit reached its pre-attempt AMP or physical capacity.")
    return True


def observed_step(base, native, observer, teacher, student, optimizer, scaler, batch, pad, cfg, trial, expected):
    torch = base.torch
    device = next(student.parameters()).device
    torch.cuda.synchronize(device)
    peak = {"baseline_allocated": torch.cuda.memory_allocated(device),
            "baseline_reserved": torch.cuda.memory_reserved(device)}
    torch.cuda.reset_peak_memory_stats(device)
    before = observer.signature(torch, student, optimizer)
    amp_before = scaler.state_dict().copy()
    rng = observer.rng_state(torch, device)
    start = time.perf_counter()
    with observer.observe_scaler(scaler, optimizer, student, -1) as signal:
        native_values = native.train_update(teacher, student, optimizer, scaler, batch, pad,
                    cfg["native_training"]["language"], cfg["losses"], trial, {})
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-start
    peak.update(peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device))
    after = observer.signature(torch, student, optimizer)
    amp_after = scaler.state_dict().copy()
    relation = native_values["relation"]
    support = {key:relation[key] for key in ("keys","pairs","triples")}
    need(base.digest(support) == expected["relation_sha256"] and
         len(support["pairs"]) == expected["pair_occurrences"] and
         native_values["valid_targets"] == expected["owned_targets"] and
         all(p.grad is None for p in teacher.parameters()),
         "Native sparse relation support, loss route or teacher differs.")
    calls = signal["optimizer_step_calls"]
    inf = signal["amp_found_inf"]
    need(bool(inf) and native_values["scale_before"]==amp_before["scale"] and
         native_values["scale_after"]==amp_after["scale"], "Missing or inconsistent native GradScaler observation.")
    applied = native_values["optimizer_applied"]
    if applied:
        need(calls == 1 and all(y == x+1 for x,y in zip(before[0],after[0],strict=True))
             and all(value == 0 for _,value in inf), "Native applied update and Adam counters disagree.")
    else:
        need(calls == 0 and before == after and any(value > 0 for _,value in inf)
             and amp_after["scale"] == amp_before["scale"]*amp_before["backoff_factor"] < amp_before["scale"],
             "Unverified skipped native update. The fit cannot safely retry.")
        observer.restore_rng(torch,device,rng)
        need(observer.rng_hashes(observer.rng_state(torch,device)) == observer.rng_hashes(rng),
             "Original same-cursor dropout RNG was not restored.")
    return native_values, {"outcome":"applied" if applied else "amp_skip", "optimizer_step_calls":calls,
                           "amp_found_inf":inf, "amp_before":amp_before, "amp_after":amp_after,
                           "adam_step_before":min(before[0]), "adam_step_after":min(after[0]),
                           "rng_restored_after_skip":not applied, "synchronized_native_step_s":elapsed,
                           "gpu_memory_bytes":peak}


def completed_prefix(history, charges, arm, expected):
    step,owned,skips = 0,0,0
    for charge,event in zip(charges,history,strict=True):
        need(capacity(step,step+skips,skips),"An attempt exists beyond the last allowed scientific update.")
        obs=event["observation"]
        w=expected[step]
        need(charge["global_attempt"]==event["charged_attempt"]==step+skips+1 and
             charge["logical_step"]==event["logical_step"]==step+1 and charge["arm"]==arm and
             charge["expected_owned_targets"]==event["owned_targets"]==w["owned_targets"] and
             event["batch_sha256"]==w["batch_sha256"],"An attempted cursor or token tape differs.")
        if obs["outcome"]=="applied":
            need(obs["optimizer_step_calls"]==1 and obs["adam_step_before"]==step
                 and obs["adam_step_after"]==step+1,"Application and Adam counters differ.")
            step+=1
            owned+=w["owned_targets"]
        else:
            need(obs["outcome"]=="amp_skip" and obs["optimizer_step_calls"]==0
                 and obs["adam_step_before"]==obs["adam_step_after"]==step
                 and obs["rng_restored_after_skip"] is True,"A discarded retry lacks the recorded native AMP evidence.")
            skips+=1
    return step,owned,skips



def train_one(args, util, helper, base, native, observer, witness, plan, bundle, trial, arm, budget, identity):
    from qrkd.training_io import atomic_save, read_checkpoint
    torch = base.torch
    reg, execution, teacher, cfg, device, batches, tape, _valid, _slots = bundle
    directory = args.output/arm
    directory.mkdir(exist_ok=True)
    checkpoint, trace = directory/"student.latest.pt", directory/"fit-attempts.jsonl"
    expected = witness["steps"]
    need(len(batches)==len(expected)==127 and sum(r["pair_occurrences"] for r in expected)==507 and
         all(base.digest(rows)==r["batch_sha256"] and sum(w.owned for w in b)==r["owned_targets"]
             for rows,b,r in zip(tape,batches,expected,strict=True)), "Native fit tape differs.")
    budget.guard()
    student = base.initialized_student(reg["study_id"],plan["seed"],cfg,device)
    need(base.model_digest(student)==util.EXPECTED_INIT, "Shared initialization differs.")
    optimizer = torch.optim.AdamW(student.parameters(),**base.ADAMW)
    scaler = torch.amp.GradScaler("cuda",enabled=True)
    torch.manual_seed(plan["paired_stochastic_streams"]["dropout"])
    step, owned, skips = 0, 0, 0
    history = util.records(trace)
    if checkpoint.exists():
        saved = read_checkpoint(checkpoint)
        need(saved["identity"] == identity, "Training checkpoint belongs to another signed run.")
        step, owned, skips = saved["step"], saved["owned"], saved["skips"]
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["amp"])
        observer.restore_rng(torch,next(student.parameters()).device,(saved["cpu_rng"],saved["cuda_rng"]))
    charges = [r for r in util.records(budget.path) if r["event"]=="update_attempt"]
    need(len(charges)==len(history)==budget.attempts==step+skips and
         completed_prefix(history,charges,arm,expected)==(step,owned,skips),
         "A partially recorded attempt requires separate custody review.")
    saved_step = (step,skips) if checkpoint.exists() else None
    def save():
        nonlocal saved_step
        cpu_rng,cuda_rng = observer.rng_state(torch,next(student.parameters()).device)
        atomic_save(checkpoint,{"identity":identity,"step":step,"owned":owned,"skips":skips,
                    "student":student.state_dict(),"optimizer":optimizer.state_dict(),
                    "amp":scaler.state_dict(),"cpu_rng":cpu_rng,"cuda_rng":cuda_rng})
        saved_step = (step,skips)
    try:
        while capacity(step,budget.attempts,skips):
            row = expected[step]
            charge = budget.update(arm,step+1,row["owned_targets"])
            values, observation = observed_step(base,native,observer,teacher,student,optimizer,scaler,batches[step],
                                                 cfg.eos_token_id,reg,trial,row)
            event = {"logical_step":step+1,"charged_attempt":charge,"batch_sha256":row["batch_sha256"],
                     "owned_targets":row["owned_targets"],"values":values,"observation":observation}
            util.append(trace,event)
            history.append(event)
            if observation["outcome"]=="applied":
                step += 1
                owned += row["owned_targets"]
            else:
                skips += 1
            if observation["outcome"]=="amp_skip" or step%execution["checkpoint_every_fixed_trial_updates"]==0:
                save()
    except util.Paused:
        if saved_step!=(step,skips):
            save()
        raise
    if saved_step!=(step,skips):
        save()
    need((step,owned,budget.attempts)==(127,32976,127+skips) and
         sum(len(x["values"]["relation"]["pairs"]) for x in history if x["observation"]["outcome"]=="applied")==507,
         "Final scientific fit/tape/occurrence counts differ.")
    endpoint = util.evaluate_articles(args,helper,base,native,budget,plan,bundle,arm,127,student,directory)
    need(endpoint["owned_targets"]==118080 and budget.eval_attempted==118080,"Unexpected scored owners.")
    timing = [r["observation"]["synchronized_native_step_s"] for r in history]
    result = {"arm":arm,"applied_updates":step,"owned_training_targets":owned,"attempted_updates":budget.attempts,
              "amp_skipped_attempts":skips,"physical_fit_target_presentations":sum(r["owned_targets"] for r in history),
              "synchronized_native_step_wall_s_sum":math.fsum(timing),
              "synchronized_native_step_wall_s_median":statistics.median(timing),
              "max_gpu_bytes":{k:max(r["observation"]["gpu_memory_bytes"][k] for r in history)
                               for k in ("peak_allocated","peak_reserved")},
              "scientific_pair_occurrences":507,"checkpoint_sha256":util.sha(checkpoint),
              "student_tensor_sha256":base.model_digest(student),"endpoint":endpoint}
    helper.write_json(directory/"complete.json",result)
    return result
