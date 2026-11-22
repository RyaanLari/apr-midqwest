"""Prepare or execute one explicitly authorized W2-LU1 same-device pilot."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from budget import Budget, Paused, append, lock, records
from prepare_dev import FULL, SOURCE

SEED = 209837
EXECUTION = "W2-LU1-R1"
EXPECTED_INIT = "d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
EXPECTED_TEACHER_CUDA = "50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
REVIEW = "1b35b53da802688e4379a11556f873aedc7fc640"
EFF_SHA = "5bd95e91a38e798fb39dbe5a1f3650358b4ba606e5e099e5fdb4f21ecb33f50b"
WEIGHTS = (.1, .25, 1, 4, 16)
GPU_FINGERPRINT_FIELDS = ("name","uuid","pci.bus_id","driver_version","memory.total")
RECIPE = "WikiText-2 corrected P1 source groups, release-v2 256 fit / official-validation complement 28"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    return sha256(raw).hexdigest()


def gpu_fingerprint(selected):
    return digest({k:selected[k] for k in GPU_FINGERPRINT_FIELDS})


def machine_fingerprint():
    return sha256(platform.node().casefold().encode()).hexdigest()


def output_fingerprint(path):
    return sha256(os.path.normcase(str(path.resolve())).encode()).hexdigest()


def probe_host(output):
    fields = GPU_FINGERPRINT_FIELDS
    query = "--query-gpu="+",".join(fields)
    raw = subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader,nounits"],text=True,timeout=20)
    rows=[dict(zip(fields,(v.strip() for v in line.split(",")),strict=True)) for line in raw.splitlines() if line]
    processes=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],
                                     text=True,timeout=20)
    active=[ln.split(",")[0].strip() for ln in processes.splitlines() if "," in ln]
    print(json.dumps({"machine_node_sha256":machine_fingerprint(),
        "approved_output_path_sha256":output_fingerprint(output) if output else None,"driver_inventory":[
        {**{k:d[k] for k in ("name","driver_version","memory.total")},"fingerprint_sha256":gpu_fingerprint(d),
         "existing_compute_processes":active.count(d["uuid"])} for d in rows]},indent=2))
    return 0


def load_efficiency(path):
    need(sha(path) == EFF_SHA, "Reuse the exact tested EFF-LM-01 helper bytes.")
    spec = importlib.util.spec_from_file_location("native_efficiency_helpers", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def training_tape(train, reg, maximum):
    from qrkd.comparative_design import digest as native_digest, epoch_order, seed_for
    from qrkd.comparative_language import windows_for
    study = reg["study_id"]
    spec = reg["native_training"]["language"]
    n = spec["logical_rows"]
    need((n, spec["train_context"], spec["train_stride"]) == (4,128,64), "Native format differs.")
    epoch, pending, batches, roster = 0, [], [], []
    while len(batches) < maximum:
        for doc in epoch_order(train, study, SEED, "batch-order", epoch):
            pending.extend(windows_for(doc, train[doc], epoch, spec["train_context"], spec["train_stride"]))
            while len(pending) >= n and len(batches) < maximum:
                selected, pending = pending[:n], pending[n:]
                roster.append([{"epoch":w.epoch, "document_id":w.document_id, "start":w.start, "end":w.end,
                                "first_owned":w.first_target, "input_token_ids_sha256":native_digest(w.ids)}
                               for w in selected])
                batches.append(tuple(selected))
            if len(batches) == maximum:
                break
        epoch += 1
    seeds = {stream:seed_for(study,SEED,stream) for stream in ("initialization","batch-order","dropout","tuple-construction")}
    return batches, roster, seeds


def row_file(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    return rows


def development(base, args, helper, train_groups, reg, tokenizer, vocab):
    from qrkd.language_eval import canonical_text
    need(sha(args.validation_projection) == FULL, "Use exact independently released whole validation projection.")
    original = row_file(args.input_root / helper.LEDGER / "wikitext2.dev.jsonl")
    full = row_file(args.validation_projection)
    identity = lambda r:(r["document_id"], r["source_group"])
    need(len(original)==32 and len(full)==60 and {identity(r) for r in original} <= {identity(r) for r in full}
         and len({r["source_group"] for r in full})==60
         and all(r["split"]=="validation" and r["document_id"].startswith("wikitext2:dev:") for r in full),
         "The original and independently released validation group custody differs.")
    excluded = {r["source_group"] for r in original}
    need(not set(train_groups.values()) & {r["source_group"] for r in full}, "Fit and validation groups overlap.")
    chosen = sorted((r for r in full if r["source_group"] not in excluded), key=lambda row:row["document_id"])
    need(len(chosen) == 28, "Expected the fixed 28 whole-article complement.")
    identity_rows, valid_by_doc = [], {}
    for row in chosen:
        name = row["document_id"]
        encoded = tuple(tokenizer.encode(canonical_text(row["text"]), add_special_tokens=False).ids)
        need(len(encoded)>1 and all(0<=t<vocab for t in encoded), "Invalid public causal document targets.")
        valid_by_doc[name] = base.development_windows({name:encoded}, reg)
        identity_rows.append({"document_id":name, "source_group":row["source_group"],
                              "text_utf8_sha256":sha256(row["text"].encode()).hexdigest(),
                              "token_ids_sha256":base.digest(encoded), "tokenized_length":len(encoded),
                              "owned_targets":len(encoded)-1})
    merged = [k for _, keys in valid_by_doc.values() for k in keys]
    need(len(merged)==len(set(merged)), "Duplicate development owner.")
    return valid_by_doc, {"recipe":RECIPE, "validator_transport_sha256":SOURCE,
        "released_full_validation_sha256":FULL, "m1_original_dev_sha256":sha(args.input_root/helper.LEDGER/"wikitext2.dev.jsonl"),
        "excluded_m1_groups":32,"groups":28,"same_group_overlaps_with_fit":0,"official_test_accessed":False,
        "articles":identity_rows,"ownership_sha256":base.digest(merged),"owned_targets":len(merged),
        "evaluation":"native full-vocabulary FP64 NLL, isolated right-padded causal windows, grouped within one article",
        "attention":"SDPA, no special tokens, exactly one next-token shift, earliest full context ownership"}


def compile_plan(args, helper, base, model_recipe, kind, weight):
    reg_path = args.base_root / "configs/experiments/base002_registration.json"
    execution_path = args.base_root / "configs/experiments/base002_language_execution.json"
    reg, execution = read(reg_path), read(execution_path)
    design = read(args.base_root / reg["design_path"])
    teacher, tokenizer, origin, cfg, device = model_recipe(reg)
    train, groups, fit = base.load_lane(args.input_root/helper.LEDGER, "train", tokenizer, vocab=cfg.vocab_size)
    checkpoints = [127] if kind=="weight" else [127,254]
    batches, tape, seeds = training_tape(train, reg, checkpoints[-1])
    schedules = {str(n):{"update_count":n,"window_tape_sha256":base.digest(tape[:n]),
                         "owned_train_targets":sum(w.owned for b in batches[:n] for w in b)}
                 for n in checkpoints}
    native_reg=deepcopy(reg)
    native_reg["native_training"]["language"]["owned_train_token_floor"]=schedules[str(checkpoints[-1])]["owned_train_targets"]
    _, native_tape=base.schedule_for(train,native_reg,SEED)
    need(native_tape["scheduled_windows"]==tape,"Exact-update wrapper differs from native token-floor schedule.")
    valid, dev = development(base, args, helper, groups, reg, tokenizer, cfg.vocab_size)
    from qrkd.comparative_design import epoch_order
    policy = design["trial_policy"]
    base_trial = base.resolve_trial(policy,"trial","utility","ordinary_kd",3,SEED)
    r1 = base.resolve_trial(policy,"trial","utility","trig_r1",0,SEED)
    need((base_trial.beta, base_trial.temperature, base_trial.relation_coefficient,r1.beta,r1.temperature,
          r1.relation_coefficient,r1.scale)==(.5,2,0,.5,2,.025,1), "Native slot objective differs.")
    slots = {"ordinary_kd":base_trial,"registered_trig_r1":r1}
    if kind=="weight":
        need(weight in WEIGHTS, "Candidate coefficient must be an approved one-factor option.")
        slots["candidate_trig_r1"] = replace(r1, relation_coefficient=weight)
    else:
        need(weight is None, "Dose branch preserves the accepted coefficient.")
    plan = {"execution_id":EXECUTION,"recipe":RECIPE,"prospective_review_commit":REVIEW,
        "mode":kind,"candidate_weight":weight,"seed":SEED,"paired_stochastic_streams":seeds,
        "original_native_commit":helper.BASE,"original_input_release":helper.INPUT,
        "registration_sha256":sha(reg_path),"execution_sha256":sha(execution_path),
        "model":origin["model"],"model_revision":origin["revision"],"tokenizer_sha256":origin["tokenizer_sha256"],
        "student_architecture":{"layers":cfg.n_layer,"width":cfg.n_embd,"heads":cfg.n_head},
        "article_practical_band_nats":.02, "arms":{n:asdict(t) for n,t in slots.items()},
        "arm_order":epoch_order(slots,reg["study_id"],SEED,"utility-arm-order",0),"endpoints":checkpoints,"fit_rows":fit["counts"],"fit_payload_sha256":fit["payload_sha256"],
        "workload":{"logical_rows":4,"max_context":128,"stride":64, "native_tiled_full_vocabulary_CE_and_KD":True,
                    "no_paid_compute":True,"paired_endpoints":schedules},
        "exact_attempted_update_cap":len(slots)*checkpoints[-1],
        "exact_evaluation_target_cap":len(slots)*len(checkpoints)*dev["owned_targets"],
        "development":dev,"operations":{"optimizer":"native AdamW","tf32":False,"gpu_amp":"FP16 autocast and native GradScaler",
          "relation":"native analytic exact one-block global fidelity, ordered pairs on first semantic row",
          "eval_microbatch_rows":execution["development_microbatch_rows"],
          "eval_head_tile_tokens":execution["development_logit_tile_tokens"]}}
    return plan,(reg,execution,teacher,cfg,device,batches,tape,valid,slots)


def check_gate(args, helper):
    gate_bytes=sha(args.gate)
    need(gate_bytes==args.gate_sha256, "Approval file byte hash differs from authorized gate.")
    gate=read(args.gate)
    need(gate["schema"]=="W2-LU1-gate-v1" and gate["status"]=="authorized" and gate["execution_id"]==EXECUTION,
         "A separate positive utility launch approval is required.")
    for name, path in (("run.py",Path(__file__)),("budget.py",Path(__file__).with_name("budget.py")),
                        ("prepare_dev.py",Path(__file__).with_name("prepare_dev.py"))):
        need(gate["source_sha256"][name]==sha(path), f"Approved utility source differs: {name}")
    need(gate["native_commit"]==helper.BASE and gate["input_release"]==helper.INPUT and
         gate["independent_review_commit"]==REVIEW and gate["primary_seed"]==SEED and
         gate["protected_lanes"] is False and gate["paid_compute"] is False and gate["owner_custody_ref"] and
         gate["expected_teacher_fp16_tensor_sha256"]==EXPECTED_TEACHER_CUDA and
         gate["expected_student_initialization_sha256"]==EXPECTED_INIT and
         gate["approved_output_path_sha256"]==output_fingerprint(args.output),
         "Launch approval cannot change the initial-pilot scientific and custody boundaries.")
    branch=gate["registered_plan"]
    need((branch["mode"]=="weight" and branch["candidate_weight"] in WEIGHTS and
          gate["prospective_decision"]["candidate_lambda"]==branch["candidate_weight"]) or
         (branch["mode"]=="dose" and branch["candidate_weight"] is None),
         "The approved method factor differs from the freeze decision.")
    limits=gate["limits"]
    keys=("max_utility_wall_s","initial_pilot_prior_gpu_s","campaign_prior_gpu_s","max_utility_updates",
          "max_evaluation_targets","reserve_drain_s")
    need(all(isinstance(limits[key],(int,float)) and not isinstance(limits[key],bool) and
             math.isfinite(limits[key]) and limits[key]>=0 for key in keys),
         "Every cost grant must be finite and nonnegative.")
    need(30<=limits["reserve_drain_s"]<=120 and limits["max_utility_wall_s"]>limits["reserve_drain_s"] and
         limits["initial_pilot_prior_gpu_s"]+limits["max_utility_wall_s"]<=3600 and
         limits["campaign_prior_gpu_s"]+limits["max_utility_wall_s"]<=14400 and
         limits["campaign_prior_gpu_s"]>=limits["initial_pilot_prior_gpu_s"],
         "The approved cumulative wall or drain allocation is invalid.")
    owner=gate["owner"]
    need(args.owner_id==owner["native_thread_id"] and owner["machine_node_sha256"]==machine_fingerprint(),
         "This run has a different approved operator or host.")
    entry=os.environ.get("CODEX_THREAD_ID")
    need(not entry or entry==args.owner_id,"Native environment reports a different owner thread.")
    return gate,gate_bytes


def verify_physical_gpu(args, helper, gate):
    gpu=helper.choose_gpu(args.device_policy)
    actual=gpu["selected"]
    approved=gate["owner"]["gpu"]
    need(gpu_fingerprint(actual)==approved["fingerprint_sha256"] and
         all(actual[k]==approved[k] for k in ("name","driver_version","memory.total")),
         "Physical GPU identity differs from the approved remote owner attachment.")
    probe=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],
                                  text=True,timeout=20)
    need(not any(line.split(",")[0].strip()==actual["uuid"] for line in probe.splitlines()),
         "This assigned physical GPU already has a compute process.")
    return gpu


def parameter_probe(base, native, plan, bundle):
    torch=base.torch
    reg,_,teacher,cfg,device,batches,_,_,slots = bundle
    student=base.initialized_student(reg["study_id"],SEED,cfg,device)
    torch.manual_seed(plan["paired_stochastic_streams"]["dropout"])
    ids,attention,_=base.collate(batches[0][:1],cfg.eos_token_id,device)
    with torch.no_grad():
        ht=native._hidden(teacher,ids,attention)
    hs=native._hidden(student,ids,attention)
    names, log=native._semantic_terms(hs,ht,batches[0][0],slots["registered_trig_r1"],
                                     reg["native_training"]["language"],reg["losses"],{})
    loss=names["relation"]
    weight=student.transformer.h[-1].mlp.c_proj.weight
    gradient=torch.autograd.grad(loss,weight)[0]
    norm=float(gradient.norm())
    need(math.isfinite(norm) and norm>0 and all(p.grad is None for p in teacher.parameters()),
         "The real gradient probe is stationary or teacher gradients are present.")
    return {"initialization_sha256":base.model_digest(student),"layer":"last MLP output projection weight",
            "phase":"fit-only autograd diagnostic","unweighted_huber":float(loss.detach()),
            "unweighted_relation_gradient_l2":norm, "relation_keys":log,
            "optimizer_updates":0,"development_scores":0,"device":str(device)}


def evaluate_articles(args, helper, base, native, budget, plan, bundle, arm, step, student, directory):
    _,execution,_,cfg,_,_,_,valid,_=bundle
    root=directory/f"dev-step-{step:04d}"
    root.mkdir(exist_ok=True)
    expected={r["document_id"]:r for r in plan["development"]["articles"]}
    rows=[]
    cost_rows=records(budget.path)
    reserved={(r["arm"],r["logical_step"],r.get("doc_id")) for r in cost_rows if r["event"]=="evaluation_attempt"}
    for index, (doc_id,(windows,keys)) in enumerate(valid.items()):
        file=root/f"article-{index:02d}.json"
        if file.exists():
            scored=read(file)
            need(scored["article_id"]==doc_id and scored["per_article"]["valid_tokens"]==len(keys) and
                 scored["dev_ids_sha256"]==plan["development"]["ownership_sha256"], "Stored article receipt differs.")
        else:
            need((arm,step,doc_id) not in reserved, "Unclosed article score spent its granted target allocation.")
            budget.evaluate(arm,step,len(keys),doc_id)
            start=time.perf_counter()
            scored=native.evaluate(student,windows,keys,cfg.eos_token_id,execution["development_logit_tile_tokens"],
                                   microbatch_rows=execution["development_microbatch_rows"])
            base.torch.cuda.synchronize()
            need(scored["valid_tokens"]==expected[doc_id]["owned_targets"] and scored["owned_key_sha256"]==base.digest(keys)
                 and len(scored["documents"])==1, "Native article score ownership differs.")
            scored={"article_id":doc_id,"dev_ids_sha256":plan["development"]["ownership_sha256"],
                    "elapsed_wall_s":time.perf_counter()-start, "per_article":scored}
            helper.write_json(file,scored)
        rows.append(scored)
    total=math.fsum(r["per_article"]["total_nll"] for r in rows)
    count=sum(r["per_article"]["valid_tokens"] for r in rows)
    need(count==plan["development"]["owned_targets"], "Per-article aggregation has the wrong denominator.")
    result={"arm":arm,"step":step,"nll_sum":total,"owned_targets":count,"mean_nll":total/count,
            "perplexity":math.exp(total/count),"articles":rows}
    helper.write_json(directory/f"endpoint-{step:04d}.json",result)
    return result


def fit_arm(args, helper, base, native, budget, plan, bundle, arm, identity_sha):
    from qrkd.training_io import atomic_save, read_checkpoint
    torch=base.torch
    reg,execution,teacher,cfg,device,batches,_,_,slots=bundle
    directory=args.output/arm
    directory.mkdir(exist_ok=True)
    terminal=directory/"complete.json"
    if terminal.exists():
        return read(terminal)
    budget.guard()
    student=base.initialized_student(reg["study_id"],SEED,cfg,device)
    initial=base.model_digest(student)
    need(initial==EXPECTED_INIT,"Approved seeded student initialization differs.")
    optimizer=torch.optim.AdamW(student.parameters(),**base.ADAMW)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    checkpoint=directory/"student.latest.pt"
    state_identity={"execution":identity_sha,"arm":arm,"initialization_sha256":initial,"trial":asdict(slots[arm])}
    torch.manual_seed(plan["paired_stochastic_streams"]["dropout"])
    step, owned = 0, 0
    if checkpoint.exists():
        saved=read_checkpoint(checkpoint)
        need(saved["identity"]==state_identity,"Checkpoint has a different signed run identity.")
        step,owned=saved["step"],saved["owned"]
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["amp"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"],0)
    charges=[r for r in records(budget.path) if r["event"]=="update_attempt" and r["arm"]==arm]
    need([r["logical_step"] for r in charges]==list(range(1,step+1)),
         "An interrupted update charge lies beyond this checkpoint. A fresh grant is necessary for any replay.")
    need(owned==sum(w.owned for g in batches[:step] for w in g),"Checkpoint token dose differs.")
    saved_step=step if checkpoint.exists() else None
    def save():
        nonlocal saved_step
        atomic_save(checkpoint, {"identity":state_identity,"step":step,"owned":owned,"student":student.state_dict(),
                    "optimizer":optimizer.state_dict(),"amp":scaler.state_dict(),"cpu_rng":torch.get_rng_state(),
                    "cuda_rng":torch.cuda.get_rng_state(0)})
        saved_step=step
    scores=[]
    try:
        for endpoint in plan["endpoints"]:
            while step < endpoint:
                batch=batches[step]
                valid=sum(w.owned for w in batch)
                attempt=budget.update(arm,step+1,valid)
                start=time.perf_counter()
                values=native.train_update(teacher,student,optimizer,scaler,batch,cfg.eos_token_id,
                            reg["native_training"]["language"],reg["losses"],slots[arm],{})
                torch.cuda.synchronize()
                need(values["valid_targets"]==valid and values["optimizer_applied"],
                     "The exact scheduled attempt failed token-ownership or GradScaler-applied gate.")
                need((values["relation"] is None)==(arm=="ordinary_kd"),"Wrong native relation route.")
                step+=1
                owned+=valid
                append(directory/"optimizer-steps.jsonl",{"step":step,"charged_global_attempt":attempt,
                       "owned_so_far":owned,"wall_s":time.perf_counter()-start,"values":values})
                if step%execution["checkpoint_every_fixed_trial_updates"]==0:
                    save()
            entry=directory/f"endpoint-{endpoint:04d}.json"
            if entry.exists():
                scores.append(read(entry))
                continue
            need(step==endpoint and owned==plan["workload"]["paired_endpoints"][str(endpoint)]["owned_train_targets"],
                 "Development scoring needs the exact trained checkpoint and owned dose.")
            if saved_step!=step:
                save()
            scores.append(evaluate_articles(args,helper,base,native,budget,plan,bundle,arm,step,student,directory))
    except Paused:
        if saved_step!=step:
            save()
        raise
    result={"arm":arm,"applied_updates":step,"owned_training_targets":owned,"initialization_sha256":initial,
            "checkpoint_sha256":sha(checkpoint),"student_tensor_sha256":base.model_digest(student),
            "endpoints":scores}
    helper.write_json(terminal,result)
    return result


def run_gpu(args, helper, gate, gate_sha):
    passport=args.output/"gate.json"
    if passport.exists():
        need(sha(passport)==gate_sha,"Existing instance binds a different signed launch gate.")
    else:
        with passport.open("xb") as handle:
            handle.write(args.gate.read_bytes())
    result=None
    budget=None
    start=time.monotonic()
    try:
        budget=Budget(args.output/"budget.jsonl",gate_sha,gate["limits"],args.segment_minutes,args.stop_file)
        budget.guard()
        provenance=helper.verify_inputs(args)
        gpu=verify_physical_gpu(args,helper,gate)
        modules=helper.load_native(args.base_root)
        base,_,_,_,_,native=modules
        runtime=helper.bind(args,base,gpu)
        args.device="cuda"
        budget.guard()
        plan,bundle=compile_plan(args,helper,base,lambda reg:base.model_inputs(
            args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),
            gate["registered_plan"]["mode"],gate["registered_plan"]["candidate_weight"])
        limits=gate["limits"]
        need(digest(plan)==gate["compiled_plan_sha256"] and
             limits["max_utility_updates"]==plan["exact_attempted_update_cap"] and
             limits["max_evaluation_targets"]==plan["exact_evaluation_target_cap"],"Actual compiled plan differs from sealed grant.")
        if not (args.output/"compiled-plan.json").exists():
            helper.write_json(args.output/"compiled-plan.json",plan)
        _,_,teacher,_,_,_,_,_,_=bundle
        initial_teacher=base.model_digest(teacher)
        need(initial_teacher==EXPECTED_TEACHER_CUDA,"Approved frozen FP16 teacher tensor digest differs.")
        selected=runtime["gpu"]["selected"]
        hardware={k:selected[k] for k in ("name","driver_version","memory.total","compute_cap")}
        hardware["fingerprint_sha256"]=gpu_fingerprint(selected)
        runtime["gpu"]={**hardware,"cuda_name":runtime["gpu"]["cuda_name"],
                        "index_in_process":runtime["gpu"]["index_in_process"],
                        "properties_vram_bytes":runtime["gpu"]["properties_vram_bytes"],
                        "machine_node_sha256":machine_fingerprint()}
        identity={"gate_sha256":gate_sha,"execution_id":EXECUTION,"compiled_plan_sha256":digest(plan),
                  "device":hardware,"torch":runtime["torch"],"native_commit":helper.BASE,"logical_cpu":runtime["logical_cpu"],
                  "model_teacher_sha256":initial_teacher,"precision":"FP16 native AMP with GradScaler, TF32 disabled"}
        identity_file=args.output/"identity.json"
        if identity_file.exists():
            need(read(identity_file)==identity,"Resume identity changed.")
        else:
            helper.write_json(identity_file,identity)
            helper.write_json(args.output/"provenance.json",{"source":provenance,"runtime":runtime,"argv":[sys.executable,*sys.argv]})
        completed=[fit_arm(args,helper,base,native,budget,plan,bundle,arm,digest(identity)) for arm in plan["arm_order"]]
        need(len({r["initialization_sha256"] for r in completed})==1 and base.model_digest(teacher)==initial_teacher and
             budget.attempts==plan["exact_attempted_update_cap"] and budget.eval_attempted==plan["exact_evaluation_target_cap"],
             "Final paired initialization, teacher, applied budget or evaluation charge differs.")
        pairs=[]
        by_arm={arm["arm"]:arm["endpoints"] for arm in completed}
        for i, step in enumerate(plan["endpoints"]):
            kd=by_arm["ordinary_kd"][i]["mean_nll"]
            r1=by_arm["registered_trig_r1"][i]["mean_nll"]
            pairs.append({"step":step,"arm":"registered_trig_r1","arm_minus_kd_nats":r1-kd})
            if "candidate_trig_r1" in by_arm:
                stronger=by_arm["candidate_trig_r1"][i]["mean_nll"]
                pairs.append({"step":step,"arm":"candidate_trig_r1","arm_minus_kd_nats":stronger-kd,
                              "arm_minus_registered_trig_r1_nats":stronger-r1})
        result={"status":"complete","arms":completed,"seed":SEED,"pair_outcomes":pairs,
                "exact_scope":"single paired exploratory development pilot, no protected scores"}
    except Paused as error:
        result={"status":"paused","reason":str(error)}
    except Exception:
        result={"status":"failed","error":traceback.format_exc()}
    finally:
        if budget is not None:
            budget.close(result["status"] if result else "failed")
        if result is not None:
            result.update(gate_sha256=gate_sha,invocation_wall_s=time.monotonic()-start,finished_utc=utc())
            helper.write_json(args.output/"latest-run-status.json",result)
    print(json.dumps({"status":result["status"],"output":str(args.output)},allow_nan=False))
    return int(result["status"]=="failed")


def main():
    if sys.argv[1:2]==["--probe-host"]:
        probe=argparse.ArgumentParser(description="Read physical GPU inventory and stable launch fingerprints.")
        probe.add_argument("--output",type=Path)
        return probe_host(probe.parse_args(sys.argv[2:]).output)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("cpu-dry","gpu"),required=True)
    for field in ("base-root","input-root","efficiency-runner","validation-projection","output"):
        parser.add_argument("--"+field,required=True,type=Path)
    parser.add_argument("--branch",choices=("weight","dose"),help="CPU-prospective recipe")
    parser.add_argument("--candidate-weight",type=float)
    parser.add_argument("--gate",type=Path)
    parser.add_argument("--gate-sha256")
    parser.add_argument("--owner-id")
    parser.add_argument("--cpu-core",type=int,default=1)
    parser.add_argument("--device-policy",choices=("auto-eligible","rtx4080","rtx4070-laptop"),default="auto-eligible")
    parser.add_argument("--stop-file",type=Path)
    parser.add_argument("--segment-minutes",type=float,default=59)
    args=parser.parse_args()
    for field in ("base_root","input_root","efficiency_runner","validation_projection","output","gate","stop_file"):
        value=getattr(args,field)
        if value is not None:
            setattr(args,field,value.resolve())
    helper=load_efficiency(args.efficiency_runner)
    if args.mode=="gpu":
        if not (args.gate and args.gate_sha256 and args.owner_id and args.stop_file) or args.branch or args.candidate_weight is not None:
            parser.error("GPU requires a separate hash-bound gate and owner; only the gate chooses the scientific recipe.")
        if not 0 < args.segment_minutes <= 60:
            parser.error("Invalid segment wall bound.")
        gate,gate_sha=check_gate(args,helper)
        need(args.output.name==EXECUTION,"Use the exact dedicated utility execution output name.")
        args.output.mkdir(parents=True,exist_ok=True)
        with ExitStack() as stack:
            stack.enter_context(lock(args.output.parent/".eff-family-remote-gpu.lock"))
            stack.enter_context(lock(args.output/".utility-writer.lock"))
            existing=args.output/"latest-run-status.json"
            if existing.exists() and read(existing)["status"]=="complete":
                print("The authorized checkpoint panel already completed. No additional work.")
                return 0
            return run_gpu(args,helper,gate,gate_sha)
    if args.gate or args.gate_sha256 or args.owner_id or args.stop_file:
        parser.error("CPU dry is a separate read-only rehearsal and does not consume approval gates.")
    if not args.branch:
        parser.error("CPU-dry requires a named prospective weight or dose branch.")
    args.output.mkdir(parents=True,exist_ok=False)
    args.device="cpu"
    start=time.monotonic()
    try:
        provenance=helper.verify_inputs(args)
        base,_,_,_,_,native=helper.load_native(args.base_root)
        runtime=helper.bind(args,base,None)
        plan,bundle=compile_plan(args,helper,base,lambda reg:base.model_inputs(
            args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg),args.branch,args.candidate_weight)
        probe=parameter_probe(base,native,plan,bundle)
        need(probe["initialization_sha256"]==EXPECTED_INIT,"CPU preflight initialization differs.")
        seed_plan=args.output/"compiled-plan.json"
        helper.write_json(seed_plan,plan)
        receipt={"status":"complete","source":provenance,"runtime":runtime,"probe":probe,
                 "compiled_plan_sha256":digest(plan),"compiled_plan_file_sha256":sha(seed_plan),"optimizer_updates":0,
                 "tape_replay_sha256":base.digest(bundle[6]),"dev_scores":0,"wall_s":time.monotonic()-start,
                 "protected_access":False,"argv":[sys.executable,*sys.argv]}
        code=0
    except Exception:
        receipt={"status":"failed","error":traceback.format_exc(),"wall_s":time.monotonic()-start,
                 "optimizer_updates":0,"dev_scores":0}
        code=1
    helper.write_json(args.output/"dry-receipt.json",receipt)
    print(json.dumps({"status":receipt["status"],"receipt_sha256":sha(args.output/"dry-receipt.json")}))
    return code


if __name__=="__main__":
    raise SystemExit(main())
