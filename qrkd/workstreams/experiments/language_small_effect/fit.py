"""Native cold fit and per-arm article receipts, all kept in peer-local escrow."""

from dataclasses import replace
import math
import time

from contract import DOSE, TOKENS, DEV, EDGES, KD, L2, TAPE, OWNERS, capacity, need, sha


def observe_route(base, native, observer, teacher, student, optimizer, scaler, batch, cfg, reg,
                  trial, arm, expected, logical_step):
    torch = base.torch
    device = next(student.parameters()).device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    memory = {"baseline_allocated": torch.cuda.memory_allocated(device),
              "baseline_reserved": torch.cuda.memory_reserved(device)}
    original = observer.signature(torch,student,optimizer)
    scale0 = scaler.state_dict().copy()
    rng0 = observer.rng_state(torch,device)
    started = time.perf_counter()
    with observer.observe_scaler(scaler,optimizer,student,-1) as signal:
        result = native.train_update(teacher,student,optimizer,scaler,batch,cfg.eos_token_id,
                                     reg["native_training"]["language"],reg["losses"],trial,{})
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-started
    memory.update(peak_allocated=torch.cuda.max_memory_allocated(device),
                  peak_reserved=torch.cuda.max_memory_reserved(device))
    final = observer.signature(torch,student,optimizer)
    scale1 = scaler.state_dict().copy()
    relation = result["relation"]
    if arm == KD:
        need(relation is None, "Ordinary KD unexpectedly executed an auxiliary term.")
    else:
        keys = {key:relation[key] for key in ("keys","pairs","triples")}
        need(base.digest(keys) == expected["relation_sha256"]
             and len(keys["pairs"]) == expected["pair_occurrences"]
             and set(relation["raw_losses"]) == ({"relation"} if keys["pairs"] else set()),
             "The row-L2 relation changed native graph, multiplicity, or raw reduction.")
    loss = (.5*result["task_ce_sum"]+.5*result["kd_sum"])/expected["owned_targets"]
    if relation:
        loss += trial.relation_coefficient*relation["raw_losses"].get("relation",0)
    need(result["valid_targets"] == expected["owned_targets"] and math.isclose(loss,result["objective"],rel_tol=0,abs_tol=3e-6)
         and all(p.grad is None for p in teacher.parameters()),
         "Native target count, matched loss reduction, or frozen teacher differs.")
    need(set(original[0]) == {logical_step-1}, "Adam start counters differ from scientific cursor.")
    calls, inf = signal["optimizer_step_calls"], signal["amp_found_inf"]
    need(bool(inf) and all(math.isfinite(v) and v >= 0 for _,v in inf)
         and scale0["scale"] == result["scale_before"] and scale1["scale"] == result["scale_after"],
         "Native GradScaler evidence is absent or changed.")
    applied = result["optimizer_applied"] is True
    if applied:
        need(calls == 1 and set(final[0]) == {logical_step} and all(v == 0 for _,v in inf),
             "Native apply disagrees with the Adam callback, counters, or GradScaler.")
        replay_rng = None
    else:
        need(calls == 0 and original == final and any(v > 0 for _,v in inf)
             and scale1["scale"] == scale0["scale"]*scale0["backoff_factor"] < scale0["scale"],
             "A failed update is not a verified native AMP backoff.")
        observer.restore_rng(torch,device,rng0)
        replay_rng = observer.rng_hashes(observer.rng_state(torch,device))
        need(replay_rng == observer.rng_hashes(rng0), "Armed retry has different stochastic state.")
    return result, {"outcome":"applied" if applied else "amp_skip","optimizer_step_calls":calls,
                    "adam_step_before":logical_step-1,"adam_step_after":logical_step if applied else logical_step-1,
                    "amp_before":scale0,"amp_after":scale1,"amp_found_inf":inf,"retry_rng_hashes":replay_rng,
                    "synchronized_native_step_s":elapsed,"gpu_memory_bytes":memory}


def train_and_score(args, util, helper, base, native, observer, plan, bundle, witness, row, arm, pair_path,
                    budget, identity_sha):
    from qrkd.comparative_design import seed_for
    from qrkd.training_io import atomic_save
    torch = base.torch
    reg, _, teacher, cfg, device, batches, _, _, slots = bundle
    seed = row["master_seed"]
    label = f"seed-{seed}/{arm}"
    directory = pair_path/arm
    directory.mkdir()
    checkpoint = directory/"student.latest.pt"
    trace = directory/"fit-attempts.jsonl"
    budget.guard()
    started = time.perf_counter()
    trial = replace(slots["ordinary_kd" if arm == KD else "registered_trig_r1"], seed=seed)
    need(seed_for(reg["study_id"],seed,"initialization",0) == row["initialization_seed"] and
         seed_for(reg["study_id"],seed,"dropout",0) == row["dropout_seed"],
         "Native initialization or dropout stream differs from the registered roster.")
    student = base.initialized_student(reg["study_id"],seed,cfg,device)
    optimizer = torch.optim.AdamW(student.parameters(),**base.ADAMW)
    scaler = torch.amp.GradScaler("cuda",enabled=True)
    torch.manual_seed(row["dropout_seed"])
    device = next(student.parameters()).device
    initial = {"seed":seed,"initialization_seed":row["initialization_seed"],"dropout_seed":row["dropout_seed"],
               "student_initialization_sha256":base.model_digest(student),"rng":observer.rng_hashes(observer.rng_state(torch,device)),
               "optimizer_groups":optimizer.state_dict()["param_groups"],"optimizer_empty":not bool(optimizer.state),
               "initial_amp":scaler.state_dict(),"cold_start":True,"checkpoint_donor":None,
               "teacher_sha256":util.EXPECTED_TEACHER_CUDA,"device_dtype":str(next(student.parameters()).dtype),
               "fit_tape_sha256":TAPE,"ownership_sha256":OWNERS}
    init_file = pair_path/"initial-state.json"
    if init_file.exists():
        need(util.digest(initial) == util.digest(util.read(init_file)), "Paired arm initialization, RNG, or Adam setup changed.")
    else:
        helper.write_json(init_file,initial)
    helper.write_json(directory/"restore.json",initial)
    setup_s = time.perf_counter()-started
    step, owned, attempts, physical, skips, edges = 0, 0, 0, 0, 0, 0
    saved = None
    meter = []
    def save():
        nonlocal saved
        cpu_rng, cuda_rng = observer.rng_state(torch,device)
        atomic_save(checkpoint,{"identity_sha256":identity_sha,"label":label,"step":step,"owned":owned,
                                "skips":skips,"physical_attempts":attempts,"physical_targets":physical,
                                "student":student.state_dict(),"optimizer":optimizer.state_dict(),
                                "amp":scaler.state_dict(),"cpu_rng":cpu_rng,"cuda_rng":cuda_rng})
        saved = (step, attempts)
    fit_started = time.perf_counter()
    try:
        while capacity(step,attempts,skips):
            expected = witness[step]
            charged = budget.update(label,step+1,expected["owned_targets"])
            attempts += 1
            physical += expected["owned_targets"]
            values, observation = observe_route(base,native,observer,teacher,student,optimizer,scaler,batches[step],
                                                cfg,reg,trial,arm,expected,step+1)
            util.append(trace,{"logical_step":step+1,"charged_attempt":charged,"arm_attempt":attempts,
                               "owned_targets":expected["owned_targets"],"batch_sha256":expected["batch_sha256"],
                               "reference_relation_sha256":expected["relation_sha256"],
                               "pair_occurrences":expected["pair_occurrences"] if arm == L2 else 0,
                               "observation":observation,"values":values})
            meter.append(observation)
            if observation["outcome"] == "applied":
                step += 1
                owned += expected["owned_targets"]
                edges += expected["pair_occurrences"] if arm == L2 else 0
                if step in (32,64,96,DOSE):
                    save()
            else:
                skips += 1
    except util.Paused:
        if saved != (step,attempts):
            save()
        raise
    need(step == DOSE and owned == TOKENS and edges == (EDGES if arm == L2 else 0),
         "Scientific terminal dose or relation occurrence count differs.")
    fit_s = time.perf_counter()-fit_started
    training = {"arm":arm,"seed":seed,"label":label,"coefficient":trial.relation_coefficient,
                "scientific_updates":step,"owned_training_targets":owned,"relation_occurrences":edges,
                "physical_attempts":attempts,"physical_training_target_presentations":physical,
                "verified_amp_skips":skips,"fit_tape_sha256":TAPE,"ownership_sha256":OWNERS,
                "initialization_sha256":initial["student_initialization_sha256"],
                "teacher_sha256":initial["teacher_sha256"],"checkpoint_sha256":sha(checkpoint),
                "checkpoint_bytes":checkpoint.stat().st_size,"final_student_sha256":base.model_digest(student),
                "fit_attempts_sha256":sha(trace),"initial_state_sha256":sha(directory/"restore.json"),
                "setup_wall_s":setup_s,"fit_wall_s":fit_s,
                "summed_synchronized_update_wall_s":math.fsum(r["synchronized_native_step_s"] for r in meter),
                "max_update_allocated_bytes":max(r["gpu_memory_bytes"]["peak_allocated"] for r in meter),
                "max_update_reserved_bytes":max(r["gpu_memory_bytes"]["peak_reserved"] for r in meter)}
    helper.write_json(directory/"fit-receipt.json",training)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    score_started = time.perf_counter()
    endpoint = util.evaluate_articles(args,helper,base,native,budget,plan,bundle,label,DOSE,student,directory)
    need(len(endpoint["articles"]) == 28 and endpoint["owned_targets"] == DEV,
         "Terminal did not score the whole enrolled 28-article development set.")
    score_s = time.perf_counter()-score_started
    report = {**training,"evaluation_wall_s":score_s,"owned_development_targets":DEV,
              "max_evaluation_allocated_bytes":torch.cuda.max_memory_allocated(device),
              "max_evaluation_reserved_bytes":torch.cuda.max_memory_reserved(device),
              "endpoint_sha256":sha(directory/"endpoint-0127.json"),
              "article_sha256":[sha(p) for p in sorted((directory/"dev-step-0127").glob("article-*.json"))],
              "arm_wall_s":time.perf_counter()-started}
    need(len(report["article_sha256"]) == 28,"A native article sidecar is absent.")
    helper.write_json(directory/"complete.json",report)
    return report
