"""Fit-only WikiText geometry probe, C01 eligibility resolution and future causal runs."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["USE_TF"]="0"
os.environ["USE_FLAX"]="0"

import torch
import geometry as g

ROOT=Path(__file__).resolve().parents[3]
CFG=ROOT/"configs/experiments/geom001_w2_v1.json"
PROTOCOL=ROOT/"research/protocols/GEOM-001-W2-V1.md"
PIN_PATHS=("scripts/run_comparative_language.py","scripts/run_language_distillation.py",
           "src/qrkd/comparative_language.py","src/qrkd/comparative_language_train.py",
           "src/qrkd/comparative_language_jobs.py","src/qrkd/comparative_relations.py",
           "src/qrkd/comparative_design.py","src/qrkd/features.py","src/qrkd/language_training.py",
           "src/qrkd/language_eval.py","src/qrkd/dense.py","src/qrkd/baselines.py",
           "configs/experiments/base002_language_execution.json","configs/experiments/base002_registration.json",
           "workstreams/reviewer/proto001/design.json")
DEV_KEYS="4fceb36804ff38c7b0429c2c50556a247677d3a8ed3a1801468188c02f33d600"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,value):
    p=Path(path)
    tmp=p.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(p)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def git(cwd,*cmd):
    return subprocess.check_output(["git","-C",str(cwd),*cmd],timeout=20)


def pinned(source,conf):
    origin=git(source,"rev-parse","HEAD").decode().strip()
    if origin!=conf["base_source"] or git(source,"status","--porcelain"):
        raise ValueError("Use the unchanged clean pinned comparative language source.")
    hashes={}
    for item in PIN_PATHS:
        registered=git(source,"show",f"{origin}:{item}")
        checked=(source/item).read_bytes().replace(b"\r\n",b"\n")
        if checked!=registered:
            raise ValueError(f"Training dependency bytes changed: {item}.")
        hashes[item]=hashlib.sha256(registered).hexdigest()
    sys.path[:0]=[str(source/"scripts"),str(source/"src")]
    import run_comparative_language as base
    from qrkd import comparative_language_train as native, comparative_language_jobs as jobs
    from qrkd import comparative_design as design_api, dense, baselines
    from qrkd.language_training import _run_lock
    from qrkd.instrumentation_resources import peak_process_memory
    return base,native,jobs,design_api,dense,baselines,_run_lock,peak_process_memory,hashes


def settings(source):
    reg=read(source/"configs/experiments/base002_registration.json")
    execution=read(source/"configs/experiments/base002_language_execution.json")
    design=read(source/reg["design_path"])
    return reg,execution,design


def model_inputs(base,args,conf,registration):
    if sha(args.ledger_dir/"language-manifest.json")!=conf["release_sha256"]:
        raise ValueError("Incorrect whole-article fit/development release.")
    cpu=conf["probe_cpu"] if args.device=="cpu" else conf["run_cuda_cpu"]
    runtime=base.bind_cpu(cpu)
    if args.device=="cuda":
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.90, device=0)
        runtime.update(gpu=torch.cuda.get_device_name(0),cuda_index=0)
    teacher,tokenizer,origin,config,device=base.model_inputs(args,args.model,args.language,registration)
    origin["verified_upstream_spec002_train_sha256"]=origin.pop("train_sha256")
    origin["verified_upstream_spec002_manifest_sha256"]=origin.pop("manifest_sha256")
    origin.update(teacher_dtype=str(next(teacher.parameters()).dtype),attention=teacher.config._attn_implementation)
    train,groups,identity=base.load_lane(args.ledger_dir,"train",tokenizer,vocab=config.vocab_size)
    if identity["payload_sha256"]!=conf["fit_payload_sha256"]:
        raise ValueError("Training article bytes differ from the frozen fit bank.")
    return teacher,tokenizer,origin,config,device,train,groups,identity,runtime


def probes(student):
    return {"embedding":student.transformer.wte.weight,
            **{f"block_{k}":b.attn.c_attn.weight for k,b in enumerate(student.transformer.h)},
            "ln_f":student.transformer.ln_f.weight}


def norms(grads,anchor):
    rows={}
    for (name,g0),g1 in zip(anchor.items(),grads,strict=True):
        a=float(g0.norm())
        r=float(g1.norm()) if g1 is not None else 0
        dot=float((g0*g1).sum()) if g1 is not None else 0
        if not all(math.isfinite(v) for v in (a,r,dot)):
            raise FloatingPointError(f"Nonfinite registered derivative in {name}.")
        rows[name]={"relation_l2":r,"anchor_l2":a,"relative":r/a if a else None,
                    "cosine":dot/(a*r) if a and r else None,"connected":g1 is not None}
    return rows


def measure_relation_context(base,native,dense,baselines,teacher,student,windows,slot_trials,anchor,spec,losses,gate,dest):
    first=windows[0]
    pad=student.config.eos_token_id
    ids,att,_=base.collate(windows[:1],pad,next(student.parameters()).device)
    started=time.perf_counter()
    with g.taps(student,teacher) as saved:
        hs=native._hidden(student,ids,att)
        with torch.no_grad():
            ht=native._hidden(teacher,ids,att)
        early_s,early_t=g.earlier(student,teacher,saved)
    forward_wall=time.perf_counter()-started
    path=probes(student)
    results=[]
    for slot,trial in enumerate(slot_trials):
        native_v,native_plan=native._semantic_terms(hs,ht,first,trial,spec,losses,{})
        if len(native_plan["keys"])!=4 or len(native_plan["pairs"])!=4:
            raise ValueError("The registered real first logical row does not expose the four probe keys.")
        native_grads=torch.autograd.grad(native_v["relation"],tuple(path.values()),retain_graph=True)
        for arm,geometry in g.arm_table(trial).items():
            if arm=="kd_anchor":
                continue
            s,t=(early_s,early_t) if arm=="tap" else (hs,ht)
            start,cpu=time.perf_counter(),time.process_time()
            value,plan=g.evaluate(s,t,first,geometry,native,dense,baselines)
            if value is None:
                raise ValueError("Registered fit-only example has no eligible semantic relation.")
            raw=torch.autograd.grad(value,tuple(path.values()),retain_graph=True,allow_unused=True)
            weighted_grad=[p*geometry.coefficient if p is not None else None for p in raw]
            row=norms(weighted_grad,anchor)
            direct_live=all((p["connected"] and p["relation_l2"]>gate["relation_grad_norm_floor"])
                            if name!="block_5" or arm!="tap" else
                            (not p["connected"] and p["relation_l2"]==0) for name,p in row.items())
            anchor_live=all(p["anchor_l2"]>gate["anchor_grad_norm_floor"] for p in row.values())
            parity=None
            if arm=="base":
                parity={"loss_max_abs":float((value-native_v["relation"]).detach().abs()),
                        "block_vjp_max_abs":max(float((a-b).abs().max()) for a,b in zip(raw,native_grads,strict=True)),
                        "ordered_tuple_identity":list(plan["pairs"])==list(native_plan["pairs"]),
                        "all_token_keys_unchanged":plan["keys"]==native_plan["keys"]}
                if (parity["loss_max_abs"]>gate["base_loss_atol"] or parity["block_vjp_max_abs"]>gate["base_grad_atol"]
                    or not parity["ordered_tuple_identity"] or not parity["all_token_keys_unchanged"]):
                    raise ValueError(f"Native BASE auxiliary parity failed: {parity}")
            if arm=="normalization" and not torch.allclose(g.scaled(g.pooled(s,native._eligible_positions(first),geometry),geometry).norm(dim=-1),
                                                           s.new_full((4,),geometry.scale,dtype=torch.float32),
                                                           atol=2e-7,rtol=2e-7):
                raise ValueError("Selected row-L2 arm did not implement the declared slot amplitude.")
            results.append({"slot":slot,"arm":arm,"available":direct_live and anchor_live,
                            "loss":float(value.detach()),"weighted_loss":geometry.coefficient*float(value.detach()),
                            "plan":plan,"gradient_paths":row,"base_parity":parity,
                            "wall_seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu})
    torch.save({"native_student":hs.detach().cpu(),"native_teacher":ht.detach().cpu(),
                "prelast_student_after_ln":early_s.detach().cpu(),"prelast_teacher_after_ln":early_t.detach().cpu(),
                "valid_attention":att.cpu(),"first_row":asdict(first)},dest)
    return results,forward_wall


def fit_probe(args,conf,registration,design,modules,end):
    base,native,jobs,api,dense,baselines,*_=modules
    teacher,tokenizer,origin,config,device,train,groups,identity,runtime=model_inputs(base,args,conf,registration)
    teacher_before=base.model_digest(teacher)
    spec=registration["native_training"]["language"]
    losses=registration["losses"]
    lanes=[]
    for seed in conf["fit_seeds"]:
        schedules,schedule=base.schedule_for(train,registration,seed)
        if schedule["logical_updates"]!=127 or len(conf["probe_updates"])!=1:
            raise ValueError("Unexpected registered logical update count.")
        at=conf["probe_updates"][0]
        windows=schedules[at]
        if len(windows)!=4 or torch.cuda.is_initialized():
            raise ValueError("Fit proof expected precisely four fit rows and no CUDA usage.")
        stu=base.initialized_student(registration["study_id"],seed,config,device)
        h0=base.model_digest(stu)
        trial0=api.resolve_trial(design["trial_policy"],"trial","development",api.R1,0,seed)
        kd=replace(trial0,relation_coefficient=0)
        opt=torch.optim.AdamW(stu.parameters(),**base.ADAMW)
        scaler=torch.amp.GradScaler("cuda",enabled=False)
        tick,ctick=time.perf_counter(),time.process_time()
        update=native.train_update(teacher,stu,opt,scaler,windows,config.eos_token_id,spec,losses,kd,{})
        update_wall=time.perf_counter()-tick
        update_cpu=time.process_time()-ctick
        h1=base.model_digest(stu)
        if not update["optimizer_applied"] or h1==h0 or update["valid_targets"]!=sum(w.owned for w in windows):
            raise ValueError("The native exact-vocabulary CE/KD optimizer proof did not update the true model.")
        target_arithmetic=.5*(update["task_ce_sum"]+update["kd_sum"])/update["valid_targets"]
        objective_abs=abs(update["objective"]-target_arithmetic)
        if objective_abs>1e-6:
            raise ValueError("Full logical-row CE/KD arithmetic mismatch.")
        anchor={key:val.grad.detach().clone() for key,val in probes(stu).items()}
        del opt,stu
        gc.collect()
        fresh=base.initialized_student(registration["study_id"],seed,config,device)
        if base.model_digest(fresh)!=h0:
            raise ValueError("The geometry bank does not share the exact CE/KD initialization.")
        trials=[api.resolve_trial(design["trial_policy"],"trial","development",api.R1,slot,seed)
                for slot,_ in enumerate(design["trial_policy"]["relation_configs"])]
        pairs,forward=measure_relation_context(base,native,dense,baselines,teacher,fresh,windows,trials,anchor,spec,losses,
                                               conf["fit_gate"],args.output/f"fit-bank-{seed}.pt")
        lane={"seed":seed,"initial_model_sha256":h0,"anchor_after_one_step_sha256":h1,
              "fit_update":at,"schedule_sha256":schedule["schedule_sha256"],"dose_updates":schedule["logical_updates"],
              "dose_owned_targets":schedule["owned_tokens"],"ordered_probe_windows":schedule["scheduled_windows"][at],
              "base_ce_kd_update":update,"objective_arithmetic_abs":objective_abs,"anchor_wall_seconds":update_wall,
              "anchor_cpu_seconds":update_cpu,"one_row_bank_forward_wall_seconds":forward,"cells":pairs}
        lanes.append(lane)
        write(args.output/f"fit-seed-{seed}.json",lane)
        del fresh,anchor
        gc.collect()
        print(f"pid={os.getpid()} fit_seed={seed} owned={update['valid_targets']} full_step_s={update_wall:.3f} geometry_cells={len(pairs)}",flush=True)
        if time.monotonic()>=end:
            raise TimeoutError("Fit probe reached its declared wall allocation.")
    teacher_after=base.model_digest(teacher)
    if teacher_after!=teacher_before or any(p.grad is not None or p.requires_grad for p in teacher.parameters()):
        raise ValueError("Expected a fixed public teacher with no gradient.")
    eligibility={str(slot):all(c["available"] for lane in lanes for c in lane["cells"] if c["slot"]==slot) for slot in range(6)}
    write(args.output/"fit-gate.json",{"study":"GEOM-001-W2-V1","lane":"fit_only","development_read":False,
          "protected_read":False,"teacher_tensor_sha256_cpu_fp32":teacher_before,"source":origin,"train_identity":identity,
          "runtime":runtime,"fit_seeds":conf["fit_seeds"],"eligible_slots":eligibility,
          "paired_tapes":{str(l["seed"]):l["schedule_sha256"] for l in lanes},
          "anchor_projection_update_only_minutes":
            [l["anchor_wall_seconds"]*l["dose_updates"]/60 for l in lanes],
          "student_architecture":{"layers":config.n_layer,"width":config.n_embd,"heads":config.n_head}})
    return "complete"


def resolve(args,conf,registration,execution,design,modules):
    base,_native,_jobs,api,*_=modules
    all_trials=api.registered_queue(design,"trial")[:conf["required_c01_rows"]]
    if len(all_trials)!=24 or {s.family for s in all_trials}!={api.KD,api.R1}:
        raise ValueError("Unexpected protected C01 readiness set.")
    missing=[t.id for t in all_trials if not (args.study/"trial"/t.id/"receipt.json").is_file()]
    if missing:
        write(args.output/"selection-pending.json",{"remaining_terminal":missing,"ready":24-len(missing),"opened_outcomes":0})
        return "awaiting_c01"
    fit_dir=args.fit_probe
    proof=read(fit_dir/"manifest.json")
    if proof["status"]!="complete" or proof["mode"]!="probe" or proof["config_sha256"]!=sha(CFG):
        raise ValueError("C01 selection requires a completed unchanged fit screen.")
    fit=read(fit_dir/"fit-gate.json")
    if sha(fit_dir/"fit-gate.json")!=proof["artifacts_sha256"]["fit-gate.json"]:
        raise ValueError("Fit-only candidate gate was changed after measurement.")
    fit_initial={}
    for seed in conf["fit_seeds"]:
        path=fit_dir/f"fit-seed-{seed}.json"
        if sha(path)!=proof["artifacts_sha256"][path.name]:
            raise ValueError("A fit-only seed witness was changed.")
        fit_initial[seed]=read(path)["initial_model_sha256"]
    study=read(args.study/"study-identity.json")
    inputs=read(args.study/"study-manifest.json")
    expected={"device":"cuda","fit_payload_sha256":conf["fit_payload_sha256"],
              "development_payload_sha256":conf["dev_payload_sha256"],"development_ownership_sha256":DEV_KEYS,
              "registration_sha256":api.digest(registration),"execution_sha256":api.digest(execution)}
    if any(study[key]!=value for key,value in expected.items()):
        raise ValueError("C01 original study is not the corrected data and device contract.")
    rows=[]
    for trial in all_trials:
        loc=args.study/"trial"/trial.id
        report=read(loc/"receipt.json")
        identity=read(loc/"setup.json")["identity"] if (loc/"setup.json").exists() else None
        plan=inputs["paired_schedules"][str(trial.seed)]
        t=asdict(trial)
        if (report["trial"]!=t or (identity and (identity["trial"]!=t or any(identity[key]!=value for key,value in study.items())))
                or report["schedule_sha256"]!=plan["schedule_sha256"]
                or fit["paired_tapes"][str(trial.seed)]!=plan["schedule_sha256"]
                or (identity and identity["initialization_sha256"]!=fit_initial[trial.seed])
                or report["runtime"]["source_commit"]!=conf["base_source"]):
            raise ValueError(f"C01 read crosses immutable paired identities: {trial.id}")
        dev=report["development"]
        eligible=(identity is not None and report["status"]=="complete" and report["error"] is None and report["steps"]==report["applied_updates"]==127
                  and report["owned_train_tokens"]==plan["owned_tokens"] and dev is not None
                  and dev["owned_key_sha256"]==DEV_KEYS and dev["valid_tokens"]==129276 and math.isfinite(dev["mean_nll"]))
        if eligible and sha(loc/"student.latest.pt")!=report["checkpoint_sha256"]:
            raise ValueError(f"Selected-stage candidate archive differs: {trial.id}")
        rows.append({"trial":t,"receipt_sha256":sha(loc/"receipt.json"),"status":report["status"],"eligible":eligible,
                     "development_mean_nll":dev["mean_nll"] if dev else None,"development_owned":dev["valid_tokens"] if dev else None,
                     "active_wall_s":report["active_wall_s"],"source":str(loc),"initialization":identity["initialization_sha256"] if identity else None,
                     "end_model":report["final_model_tensor_sha256"]})
    costs=[]
    for slot in range(6):
        use=[r for r in rows if r["trial"]["family"]==api.R1 and r["trial"]["slot"]==slot]
        qualifies=len(use)==2 and all(r["eligible"] for r in use)
        costs.append({"slot":slot,"eligible":qualifies,"fit_geometry_ready":fit["eligible_slots"][str(slot)],
                      "mean_nll":math.fsum(r["development_mean_nll"] for r in use)/2 if qualifies else None})
    qualified=[k for k in costs if k["eligible"]]
    if not qualified:
        write(args.output/"selection-unavailable.json",{"terminal":rows,"slots":costs})
        return "unavailable"
    chosen=min(qualified,key=lambda k:(k["mean_nll"],k["slot"]))
    if not chosen["fit_geometry_ready"]:
        write(args.output/"selection-unavailable.json",{"terminal":rows,"slots":costs,"native_c01_winner":chosen["slot"],
                                                       "reason":"Required geometry fit checks failed at the unchanged C01 winner."})
        return "unavailable"
    trial=api.resolve_trial(design["trial_policy"],"trial","development",api.R1,chosen["slot"],conf["fit_seeds"][0])
    write(args.output/"selection.json",{"status":"resolved","study":str(args.study.resolve()),"study_identity":study,
          "study_manifest_sha256":sha(args.study/"study-manifest.json"),"fit_gate_sha256":sha(fit_dir/"fit-gate.json"),
          "config_sha256":sha(CFG),"geometry_protocol_sha256":sha(PROTOCOL),"slot":chosen["slot"],"paired_slots":costs,
          "geometry":{key:asdict(value) for key,value in g.arm_table(trial).items()},"terminal_receipts":rows})
    return "complete"


def selection_for(args,conf):
    seal=read(args.selection.parent/"manifest.json")
    if (seal["mode"]!="resolve" or seal["status"]!="complete" or seal["exit_code"]!=0
          or seal["base_commit"]!=conf["base_source"]
          or seal["artifacts_sha256"].get(args.selection.name)!=sha(args.selection)):
        raise ValueError("The selected base requires a completed resolver manifest and exact sealed bytes.")
    choice=read(args.selection)
    study=Path(choice["study"])
    if (choice["status"]!="resolved" or choice["config_sha256"]!=sha(CFG) or choice["geometry_protocol_sha256"]!=sha(PROTOCOL)
          or len(choice["terminal_receipts"])!=conf["required_c01_rows"]
          or read(study/"study-identity.json")!=choice["study_identity"]
          or sha(study/"study-manifest.json")!=choice["study_manifest_sha256"]):
        raise ValueError("Use the exact sealed C01 geometry selection receipt.")
    return choice


def future(args,conf,registration,execution,design,modules,end):
    base,native,jm,api,dense,baselines,lock,*_=modules
    choice=selection_for(args,conf)
    winner=api.resolve_trial(design["trial_policy"],"trial","development",api.R1,choice["slot"],conf["fit_seeds"][0])
    if choice["geometry"]!={key:asdict(value) for key,value in g.arm_table(winner).items()}:
        raise ValueError("The winner's sealed auxiliary levels changed.")
    teacher,tokenizer,origin,config,device,train,groups,identity,runtime=model_inputs(base,args,conf,registration)
    runtime.update(source_commit=conf["base_source"],pid=os.getpid(),argv=sys.argv)
    if args.device=="cuda":
        expected=choice["study_identity"]
        if base.model_digest(teacher)!=expected["teacher_tensor_sha256"] or origin!=expected["source"] or runtime["gpu"]!=expected["gpu"]:
            raise ValueError("Selected causal trial changed its original science device or teacher.")
    selections=read(Path(choice["study"])/"study-manifest.json")["paired_schedules"]
    schedules={s:base.schedule_for(train,registration,s) for s in conf["fit_seeds"]}
    if any(schedules[s][1]["schedule_sha256"]!=selections[str(s)]["schedule_sha256"] for s in schedules):
        raise ValueError("Selected causal run changed the native common schedule.")
    spec=registration["native_training"]["language"]
    losses=registration["losses"]
    pad=config.eos_token_id
    def make(s):
        return base.initialized_student(registration["study_id"],s,config,device)
    def stop():
        return time.monotonic()>=end or (args.stop_file and args.stop_file.exists())
    if args.mode=="calibrate":
        rows=[]
        for arm in ("base","tap","tuple_count"):
            for seed in conf["fit_seeds"]:
                if stop():
                    return "checkpointed"
                trial=api.resolve_trial(design["trial_policy"],"trial","development",api.R1,choice["slot"],seed)
                geom=g.arm_table(trial)[arm]
                s=make(seed)
                optimizer=torch.optim.AdamW(s.parameters(),**base.ADAMW)
                scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                tick,ctick=time.perf_counter(),time.process_time()
                with g.substitute(s,teacher,geom,native,dense,baselines):
                    metrics=native.train_update(teacher,s,optimizer,scaler,schedules[seed][0][0],pad,spec,losses,trial,{})
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                wall=time.perf_counter()-tick
                rows.append({"seed":seed,"arm":arm,"wall_seconds":wall,"cpu_seconds":time.process_time()-ctick,
                             "update_only_minutes_per_127_step_fit":wall*127/60,"metrics":metrics,
                             "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None})
                write(args.output/"selected-fit-only-timing.json",{"selected":choice["slot"],"device":args.device,
                                                                  "development_read":False,"rows":rows})
                del s,optimizer
        return "complete"
    dev,dev_groups,dev_m=base.load_lane(args.ledger_dir,"dev",tokenizer,vocab=config.vocab_size)
    windows,keys=base.development_windows(dev,registration)
    if (set(groups.values())&set(dev_groups.values()) or dev_m["payload_sha256"]!=conf["dev_payload_sha256"]
            or api.digest(keys)!=DEV_KEYS or len(keys)!=129276):
        raise ValueError("Paired dev ownership or group separation failed.")
    stopped=False
    results=[]
    with lock(args.output):
        for arm in conf["factors"]:
            for seed in conf["fit_seeds"]:
                if stop():
                    stopped=True
                    break
                trial=api.resolve_trial(design["trial_policy"],"trial","development",api.R1,choice["slot"],seed)
                geom=g.arm_table(trial)[arm]
                trial=replace(trial,relation_coefficient=geom.coefficient,scale=geom.scale)
                address=args.output/arm
                identity={**choice["study_identity"],"geometry":asdict(geom),"selection_sha256":sha(args.selection),
                          "scope":"wiki geometry fit/development only",
                          "own_geometry_sources":{n:sha(Path(__file__).with_name(n)) for n in ("run.py","geometry.py")}}
                jobs=jm.LanguageJobs(teacher,make,train,windows,keys,schedules,identity,
                                     registration,execution,runtime,address,pad)
                update=jm.train_update
                def wrapped(t,s,*a,**kw):
                    with g.substitute(s,t,geom,native,dense,baselines):
                        return update(t,s,*a,**kw)
                jm.train_update=wrapped
                try:
                    receipt=jm.run_language_job(jobs,trial,math.inf,stop)
                finally:
                    jm.train_update=update
                results.append({"arm":arm,"seed":seed,"receipt":receipt})
                write(args.output/"paired-development.json",{"selected_slot":choice["slot"],"rows":results})
                if receipt["status"]=="administrative_pause":
                    stopped=True
                    break
                if receipt["status"]!="complete":
                    return "failed"
            if stopped:
                break
    if stopped:
        return "checkpointed"
    by_pair={(row["arm"],row["seed"]):row["receipt"] for row in results}
    contrasts=[]
    for arm in conf["factors"]:
        if arm=="base":
            continue
        paired=[]
        for seed in conf["fit_seeds"]:
            baseline=by_pair["base",seed]["development"]
            treatment=by_pair[arm,seed]["development"]
            if baseline["owned_key_sha256"]!=DEV_KEYS or treatment["owned_key_sha256"]!=DEV_KEYS:
                raise ValueError("Completed development result changed exact-once token ownership.")
            paired.append({"seed":seed,"base_mean_nll":baseline["mean_nll"],"replacement_mean_nll":treatment["mean_nll"],
                           "owned_tokens":baseline["valid_tokens"],
                           "base_minus_replacement_utility":treatment["mean_nll"]-baseline["mean_nll"]})
        contrasts.append({"arm":arm,"scope":"primary" if arm in ("tap","pooling","normalization","tuple_count","relation_weight") else "descriptive",
                          "paired":paired})
    write(args.output/"paired-contrasts.json",{"slot":choice["slot"],"orientation":"replacement NLL minus base NLL","contrasts":contrasts})
    return "complete"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",required=True,choices=("probe","resolve","calibrate","run"))
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    for flag in ("base-root","output","study","fit-probe","model","language","ledger-dir","selection","stop-file"):
        cli.add_argument(f"--{flag}",type=Path,required=flag in ("base-root","output"))
    cli.add_argument("--wall-minutes",type=float,default=8)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    conf=read(CFG)
    if not 0<args.wall_minutes<=conf["wall_minutes_max"]:
        cli.error("Use a bounded task wall allowance.")
    if args.mode=="resolve" and not (args.study and args.fit_probe):
        cli.error("Resolution requires both the frozen fit probe and original C01 study.")
    if args.mode in ("probe","resolve") and args.device!="cpu":
        cli.error("The registered fit-only screen and readiness check use CPU.")
    if args.mode!="resolve" and not (args.model and args.language and args.ledger_dir):
        cli.error("Selected real training requires the immutable model/data paths.")
    if args.mode in ("run","calibrate") and not args.selection:
        cli.error("No causal trials or selected calibration before C01 is resolved.")
    if args.mode=="run" and args.device!="cuda":
        cli.error("Registered paired causal development reproduces the selected C01 CUDA runtime.")
    args.output.mkdir(parents=True,exist_ok=args.resume)
    t,c,started=time.perf_counter(),time.process_time(),utc()
    code=git(ROOT,"rev-parse","HEAD").decode().strip()
    print(f"pid={os.getpid()} mode={args.mode} output={args.output.resolve()}",flush=True)
    status="failed"
    error=None
    modules=None
    try:
        modules=pinned(args.base_root,conf)
        registration,execution,design=settings(args.base_root)
        end=time.monotonic()+args.wall_minutes*60
        if args.mode=="probe":
            status=fit_probe(args,conf,registration,design,modules,end)
        elif args.mode=="resolve":
            status=resolve(args,conf,registration,execution,design,modules)
        else:
            if args.device=="cuda":
                sys.path.insert(0,str(ROOT/"workstreams/experiments/rep001"))
                from continue_gpu import lease
                with lease(ROOT/"artifacts"/".rep-base-gpu-custody.lock"):
                    status=future(args,conf,registration,execution,design,modules,end)
            else:
                status=future(args,conf,registration,execution,design,modules,end)
    except (Exception,KeyboardInterrupt) as problem:
        error=f"{type(problem).__name__}: {problem}"
        traceback.print_exc()
    built={"task_id":"GEOM-001","id":"W2-V1","mode":args.mode,"device":args.device,"code_commit":code,"status":status,
           "pid":os.getpid(),"started_at":started,"finished_at":utc(),"error":error,"exit_code":int(status=="failed"),
           "config_sha256":sha(CFG),"protocol_sha256":sha(PROTOCOL),"base_commit":conf["base_source"],
           "pinned_source_file_sha256":modules[-1] if modules else None,
           "wall_seconds":time.perf_counter()-t,"cpu_seconds":time.process_time()-c,
           "peak_cpu_resident":modules[-2]() if modules else None,"argv":[sys.executable,"-s","-B","-X","utf8",*sys.argv],
           "artifacts_sha256":{p.relative_to(args.output).as_posix():sha(p) for p in args.output.rglob("*")
                               if p.is_file() and not p.name.startswith("manifest")}}
    write(args.output/f"manifest-{os.getpid()}.json",built)
    write(args.output/"manifest.json",built)
    return built["exit_code"]


if __name__=="__main__":
    raise SystemExit(main())
