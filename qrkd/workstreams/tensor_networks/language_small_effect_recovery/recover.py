"""Inner single-arm continuation. The peer supervisor owns grants, hardware identity and OS Job."""
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
import json
import math
import shutil
import time
from scope import CAND, DEV, FIT, GATE, KD, LOCK, TAPE, check, classify, journal


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def copy_exact(src,dst,h):
    check(sha(src)==h and not dst.exists(),"Source byte identity or fresh destination differs")
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
    check(sha(dst)==h,"Escrow copy differs")


def recover_one(*, actor, original_fit, args, helper, util, row, arm, grant, inventory,
                registered_rows, old_root, new_root, budget, original_identity_sha):
    """Call once per authenticated missing cell in roster order, under a separately signed grant.

    actor is precisely run_confirmation.setup(...)[0]. inventory[slot] was produced inside escrow
    by a separately validated physical receiver. It must include hashes for any durable checkpoint,
    journal, first-Job budget, shared initial-state, and completed evaluation sidecars.
    """
    check(grant["execution_id"]=="W2-SMALL-R1-C-R2" and grant["status"]=="authorized" and
          grant["original_gate_sha256"]==GATE and grant["decision_lock_sha256"]==LOCK and
          grant["administrative_stop_verified"] is True,"Missing signed administrative recovery scope")
    check(sha(original_fit.__file__)=="06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
          "Native scientific source mismatch")
    check(sha(old_root/"identity.json")==original_identity_sha==grant["original_identity_sha256"]
          and old_root.resolve()!=new_root.resolve(),"Wrong original identity or destination")
    remaining=classify(registered_rows,inventory)
    key=(row["master_seed"],arm)
    wanted=[(c["seed"],c["arm"]) for c in remaining]
    check(grant["missing_slots"]==[list(k) for k in wanted] and key in wanted,"Slot absent from frozen suffix")
    first=next((k for k in wanted if not (new_root/f"seed-{k[0]}"/k[1]/"complete.json").exists()),None)
    check(first==key,"Refit, reorder or skipped missing slot")
    cell=next(c for c in remaining if (c["seed"],c["arm"])==key)
    base,native,treatment,observer,plan,bundle,witness=actor
    route=native if arm==KD else treatment
    old_pair=old_root/"escrow"/f"seed-{key[0]}"
    old=old_pair/arm
    pair=new_root/f"seed-{key[0]}"
    pair.mkdir(parents=True,exist_ok=True)
    if (old_pair/"initial-state.json").exists():
        initial_sha=cell["pair_initial_sha256"]
        dest=pair/"initial-state.json"
        if dest.exists():check(sha(dest)==initial_sha,"Twin initial state differs")
        else:copy_exact(old_pair/"initial-state.json",dest,initial_sha)
    check(not (old/"complete.json").exists() and not (pair/arm).exists(),"Cannot replace an existing arm")
    if cell["state"]=="untouched":
        check(not old.exists(),"An untouched cell must have no first-Job arm directory")
        return original_fit.train_and_score(args,util,helper,base,route,observer,plan,bundle,witness,
                                            row,arm,pair,budget,original_identity_sha)
    return finish_partial(original_fit,args,helper,util,base,route,observer,bundle,plan,witness,
                          row,arm,cell,old,old_root,pair,budget,original_identity_sha)


def check_restored(torch,actual,expected):
    if isinstance(actual,torch.Tensor):
        check(isinstance(expected,torch.Tensor) and actual.dtype==expected.dtype and
              torch.equal(actual.detach().cpu(),expected.detach().cpu()),"Restored tensor differs")
    elif isinstance(actual,dict):
        check(isinstance(expected,dict) and actual.keys()==expected.keys(),"Restored keys differ")
        for k in actual:check_restored(torch,actual[k],expected[k])
    elif isinstance(actual,(list,tuple)):
        check(type(actual) is type(expected) and len(actual)==len(expected),"Restored sequence differs")
        for a,b in zip(actual,expected,strict=True):check_restored(torch,a,b)
    else:check(actual==expected,"Restored scalar differs")


def finish_partial(fit,args,helper,util,base,native,observer,bundle,plan,witness,row,arm,cell,
                   old,old_root,pair,budget,identity):
    from qrkd.training_io import atomic_save, read_checkpoint
    from qrkd.comparative_design import seed_for
    torch=base.torch
    reg,_,teacher,cfg,device,batches,_,_,slots=bundle
    seed=row["master_seed"]; label=f"seed-{seed}/{arm}"
    started=time.perf_counter()
    check(cell["state"] in ("partial_fit","partial_evaluation") and
          sha(old/"student.latest.pt")==cell["checkpoint"]["sha256"] and
          sha(old/"fit-attempts.jsonl")==cell["trace_sha256"] and
          sha(old_root/"budget.jsonl")==cell["original_budget_sha256"],"Wrong durable source")
    stored=read_checkpoint(old/"student.latest.pt")
    check(stored["identity_sha256"]==identity and stored["label"]==label,"Wrong checkpoint identity")
    trace=[json.loads(line) for line in (old/"fit-attempts.jsonl").read_bytes().splitlines()]
    old_budget=[json.loads(line) for line in (old_root/"budget.jsonl").read_bytes().splitlines()]
    charges=[x for x in old_budget if x["event"]=="update_attempt" and x["arm"]==label]
    snaps=journal(trace,charges,witness)
    step,skips,attempts,physical=snaps[-1]
    check(len(charges)==len(trace) and (stored["step"],stored["skips"],stored["physical_attempts"],
          stored["physical_targets"])==(step,skips,attempts,physical)==
          (cell["applied"],cell["skips"],cell["attempts"],cell["physical_targets"]),
          "Current actor requires an exact checkpoint/journal boundary")
    owned=sum(w["owned_targets"] for w in witness[:step])
    edges=sum(w["pair_occurrences"] for w in witness[:step]) if arm==CAND else 0
    check(stored["owned"]==owned and seed_for(reg["study_id"],seed,"initialization",0)==row["initialization_seed"]
          and seed_for(reg["study_id"],seed,"dropout",0)==row["dropout_seed"],"Seed/tape mismatch")
    init=read(pair/"initial-state.json")
    check(sha(old/"restore.json")==cell["restore_sha256"] and read(old/"restore.json")==init,
          "Different pair or arm cold start")
    student=base.initialized_student(reg["study_id"],seed,cfg,device)
    opt=torch.optim.AdamW(student.parameters(),**base.ADAMW)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    torch.manual_seed(row["dropout_seed"])
    check(base.model_digest(student)==init["student_initialization_sha256"] and
          base.model_digest(teacher)==init["teacher_sha256"] and init["seed"]==seed and
          init["fit_tape_sha256"]==TAPE and init["optimizer_empty"] and
          util.digest(init["optimizer_groups"])==util.digest(opt.state_dict()["param_groups"]) and
          init["initial_amp"]==scaler.state_dict() and
          observer.rng_hashes(observer.rng_state(torch,device))==init["rng"],"Original cold actor mismatch")
    student.load_state_dict(stored["student"]); opt.load_state_dict(stored["optimizer"])
    scaler.load_state_dict(stored["amp"]); observer.restore_rng(torch,device,(stored["cpu_rng"],stored["cuda_rng"]))
    check_restored(torch,student.state_dict(),stored["student"])
    check_restored(torch,opt.state_dict(),stored["optimizer"])
    check(scaler.state_dict()==stored["amp"] and all(torch.equal(a,b) for a,b in
          zip(observer.rng_state(torch,device),(stored["cpu_rng"],stored["cuda_rng"]),strict=True)),
          "Checkpoint round-trip changed AMP or RNG")
    del stored
    dest=pair/arm
    dest.mkdir()
    copy_exact(old/"restore.json",dest/"restore.json",cell["restore_sha256"])
    copy_exact(old/"fit-attempts.jsonl",dest/"fit-attempts.jsonl",cell["trace_sha256"])
    setup_s=time.perf_counter()-started
    trial=replace(slots["ordinary_kd" if arm==KD else "registered_trig_r1"],seed=seed)
    meter=[o["observation"] for o in trace]
    fit_start=time.perf_counter()
    while fit.capacity(step,attempts,skips):
        w=witness[step]; charged=budget.update(label,step+1,w["owned_targets"])
        attempts+=1; physical+=w["owned_targets"]
        vals,obs=fit.observe_route(base,native,observer,teacher,student,opt,scaler,batches[step],cfg,reg,
                                   trial,arm,w,step+1)
        util.append(dest/"fit-attempts.jsonl",{"logical_step":step+1,"charged_attempt":charged,
            "arm_attempt":attempts,"owned_targets":w["owned_targets"],"batch_sha256":w["batch_sha256"],
            "reference_relation_sha256":w["relation_sha256"],"pair_occurrences":w["pair_occurrences"] if arm==CAND else 0,
            "observation":obs,"values":vals,"physical_segment":"recovery"})
        meter.append(obs)
        if obs["outcome"]=="applied":
            step+=1; owned+=w["owned_targets"]; edges+=w["pair_occurrences"] if arm==CAND else 0
        else:skips+=1
    check((step,owned,edges)==(127,FIT,507 if arm==CAND else 0),"Final scientific dose differs")
    cp=dest/"student.latest.pt"
    if cell["state"]=="partial_evaluation":
        copy_exact(old/"student.latest.pt",cp,cell["checkpoint"]["sha256"])
    else:
        cpu,cuda=observer.rng_state(torch,device)
        atomic_save(cp,{"identity_sha256":identity,"label":label,"step":step,"owned":owned,"skips":skips,
                  "physical_attempts":attempts,"physical_targets":physical,"student":student.state_dict(),
                  "optimizer":opt.state_dict(),"amp":scaler.state_dict(),"cpu_rng":cpu,"cuda_rng":cuda})
    fit_s=time.perf_counter()-fit_start
    evaluation_charges=[x for x in old_budget if x["event"]=="evaluation_attempt" and x["arm"]==label]
    sides=cell.get("sidecars",[])
    check(len(evaluation_charges)==len(sides) and sum(x["owned_targets"] for x in evaluation_charges)
          ==cell["evaluated_targets"],"Unclosed historical score charge needs separate adjudication")
    for i,(meta,charge,dev) in enumerate(zip(sides,evaluation_charges,plan["development"]["articles"][:len(sides)],strict=True)):
        name=f"article-{i:02d}.json"
        check(charge["doc_id"]==dev["document_id"]==meta["article_id"] and
              charge["owned_targets"]==dev["owned_targets"] and charge["logical_step"]==127,
              "Original evaluation identity or order mismatch")
        copy_exact(old/"dev-step-0127"/name,dest/"dev-step-0127"/name,meta["sha256"])
    training=dict(arm=arm,seed=seed,label=label,coefficient=trial.relation_coefficient,scientific_updates=step,
        owned_training_targets=owned,relation_occurrences=edges,physical_attempts=attempts,
        physical_training_target_presentations=physical,verified_amp_skips=skips,fit_tape_sha256=TAPE,
        ownership_sha256=init["ownership_sha256"],initialization_sha256=init["student_initialization_sha256"],
        teacher_sha256=init["teacher_sha256"],checkpoint_sha256=sha(cp),checkpoint_bytes=cp.stat().st_size,
        final_student_sha256=base.model_digest(student),fit_attempts_sha256=sha(dest/"fit-attempts.jsonl"),
        initial_state_sha256=sha(dest/"restore.json"),setup_wall_s=setup_s,fit_wall_s=fit_s,
        summed_synchronized_update_wall_s=math.fsum(x["synchronized_native_step_s"] for x in meter),
        max_update_allocated_bytes=max(x["gpu_memory_bytes"]["peak_allocated"] for x in meter),
        max_update_reserved_bytes=max(x["gpu_memory_bytes"]["peak_reserved"] for x in meter),
        wall_scope="setup/fit/evaluation/arm wall fields are this recovery segment; synchronized update sums span both segments")
    helper.write_json(dest/"fit-receipt.json",training)
    torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device); ev=time.perf_counter()
    endpoint=util.evaluate_articles(args,helper,base,native,budget,plan,bundle,label,127,student,dest)
    check(endpoint["owned_targets"]==DEV and len(endpoint["articles"])==28,"Incomplete final panel")
    report={**training,"owned_development_targets":DEV,"evaluation_wall_s":time.perf_counter()-ev,
            "max_evaluation_allocated_bytes":torch.cuda.max_memory_allocated(device),
            "max_evaluation_reserved_bytes":torch.cuda.max_memory_reserved(device),
            "endpoint_sha256":sha(dest/"endpoint-0127.json"),
            "article_sha256":[sha(dest/"dev-step-0127"/f"article-{i:02d}.json") for i in range(28)],
            "arm_wall_s":time.perf_counter()-started}
    helper.write_json(dest/"complete.json",report)
    return report
