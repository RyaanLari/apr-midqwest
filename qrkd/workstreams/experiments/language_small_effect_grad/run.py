"""Measure 24 fixed P8 gradient pairs and no training or development scores."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
import statistics
from pathlib import Path
import sys
import time
import traceback

ID="W2-SMALL-R1-P8-GRAD"
NATIVE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
P8_GATE="230dca2c38ce172acff301bf0c03917065a22232e31fb4930918eaa950183c37"
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
SEEDS=(1109163036,1459189960)
ARMS=("ordinary_kd","row_l2_sparse_r1")
STATES=("cold",*ARMS)
ANCHORS=(1,43,85,127)
OWNED=(319,256,256,256)
CHECKPOINTS={
    "seed-1109163036/ordinary_kd":"9b54ae37e3480ed047293c711a7bff5023f4e192a6d87ffde53cf86717fa9a71",
    "seed-1109163036/row_l2_sparse_r1":"6c3c79c66b64842d1226d19ddcebf3488afdde7882b0f9bcc439f92923885d00",
    "seed-1459189960/ordinary_kd":"3851e8ee80a0cf4784b59792aea91869796da78048565ce75a983f2c00e47603",
    "seed-1459189960/row_l2_sparse_r1":"bdd94af9a19ed6fce3f4a7f9abbfada151bbccc73d35b93da96c2ced3f997e1b",
}
PAIR_SEALS={
    "1109163036":"29f4bc16cf47fa20da5a32cce57525874b043e34a5b08c80204f26c6ef1093a6",
    "1459189960":"b2546da44e64ce0a15131032992420b6faa96ff552e44de5c0770c0dc305842b",
}
WALL=180
DRAIN=12
OWNER="01a20287-35e1-74b0-afc2-4147f67919b6"
DEVICE="e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
NODE="5770026f4318a6c4f0fdcce691fff65a89f1a40b60a89e996c824c5507f2be00"
TEACHER="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
SOURCE={"registration":"670279478c6597660140b79a4ec90d14800c5c5e5b65740ba4254a1d6d08f787",
        "efficiency_runner":"5bd95e91a38e798fb39dbe5a1f3650358b4ba606e5e099e5fdb4f21ecb33f50b",
        "exact_route":"05c47c1ced890d158caa391105ce80e7223d71b85b50e4a0ed39a379a4328c8c",
        "objective":"73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f",
        "route":"ecd27f7401eb8a12625bdcaadd5946fdfd518bfad40167fa56cac58717ea61eb",
        "amp_observer":"b7e64f59a7a7623b68ace33b457d33e85c7dde5b33a0f2d582a0d04631ac5753",
        "fit_witness":"837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791",
        "roster":"a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0",
        "initialization":"f91bcd06ccaa3c6f6dc874f30e6475108240ec369d5165e60274113fba4d45a4"}
UTILITY={"run.py":"1bcb9a047b390c55e998bb0c485e9378231438809c9660cbd891947ff083aded",
         "budget.py":"d0b589c8c89557a0a1312e73429d4c6e8d18563a23d747ac8a5472dddaf0c373",
         "prepare_dev.py":"46bc2a54f09299c8e202138d09110458f8e197c09dab5f669134c44af014ef3c"}
HERE=Path(__file__).resolve().parent


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    actor=importlib.util.module_from_spec(spec)
    sys.modules[name]=actor
    spec.loader.exec_module(actor)
    return actor


def prepare(args):
    actual={name:sha(getattr(args,name)) for name in SOURCE}
    need(actual==SOURCE,"A frozen kernel, witness or original roster differs.")
    need({name:sha(args.utility_root/name) for name in UTILITY}==UTILITY,"Native LU1 scheduling helper changed.")
    sys.path.insert(0,str(args.utility_root))
    util=module(args.utility_root/"run.py","p8_gradient_frozen_tape_helper")
    helper=util.load_efficiency(args.efficiency_runner)
    model_inputs=verify_fit_only(args,helper)
    return util,helper,model_inputs,{name:sha(HERE/name) for name in ("run.py","probe.py")}


def verify_fit_only(args,helper):
    native=args.base_root
    need(helper.git(native,"rev-parse","HEAD").decode().strip()==NATIVE and
         not helper.git(native,"status","--porcelain"),"Require clean exact de70cf1 source.")
    source={}
    for path in helper.NATIVE_FILES:
        canonical=helper.git(native,"show",f"{NATIVE}:{path}").replace(b"\r\n",b"\n")
        current=(native/path).read_bytes().replace(b"\r\n",b"\n")
        need(current==canonical,"Native comparative actor changed.")
        source[path]=hashlib.sha256(current).hexdigest()
    inputs={}
    for relative,(length,digest) in helper.FILES.items():
        if relative.endswith("/wikitext2.dev.jsonl"):
            continue
        path=args.input_root/relative
        need(path.stat().st_size==length and sha(path)==digest,"A fit-only input release member changed.")
        inputs[relative]=digest
    return {"native":source,"fit_input_members":inputs,"development_data_payload_opened":False}


def gate_for(args,util,source):
    received=sha(args.gate)
    gate=read(args.gate)
    owner=gate["owner"]
    need(received==args.gate_sha256 and gate["execution_id"]==ID and gate["schema"]==ID+"-grant-v1"
         and gate["status"]=="authorized" and gate["source_sha256"]==source and gate["native_commit"]==NATIVE
         and gate["original_p8_gate_sha256"]==P8_GATE and gate["fit_tape_sha256"]==TAPE
         and gate["registration_sha256"]==SOURCE["registration"]
         and gate["seeds"]==list(SEEDS) and gate["steps_one_based"]==list(ANCHORS)
         and gate["states"]==list(STATES),"The separate diagnostic source, dose or fixed roster did not pass the grant.")
    need(owner["native_thread_id"]==args.owner_id==OWNER and owner["gpu"]["fingerprint_sha256"]==DEVICE
         and owner["machine_node_sha256"]==util.machine_fingerprint()==NODE
         and owner["output_path_sha256"]==util.output_fingerprint(args.output) and gate["logical_cpu"]==args.cpu_core==4
         and (owner["gpu"]["name"],owner["gpu"]["driver_version"],owner["gpu"]["memory.total"])==
                ("NVIDIA GeForce RTX 4070 Laptop GPU","610.60","8188"),"Unapproved physical device or owner.")
    prior=gate["prior_wave_outer_gpu_s"]
    reserved=gate["other_active_gpu_reservations_s"]
    need(type(prior) in (int,float) and math.isfinite(prior) and prior>=1676.2222274000524
         and type(reserved) in (int,float) and math.isfinite(reserved) and reserved==0 and prior+WALL<=14400
         and gate["hard_outer_s"]==WALL and gate["max_invocations"]==1 and gate["max_paired_probes"]==24
         and gate["fits"]==gate["development_evaluations"]==0 and gate["paid_compute"] is False
         and gate["predecessor_device_free_attested"] is True and gate["max_concurrent_gpu_owners"]==1,
         "Closed predecessor, observer quota or remaining physical allowance differs.")
    review=read(args.independent_review)
    need(sha(args.independent_review)==gate["independent_review_sha256"] and review["execution_id"]==ID
         and review["decision"]=="accepted_p8_gradient_source" and review["source_sha256"]==source,
         "An independent scoped review of exact source is required.")
    return gate,received


def verified_p8(args,gate):
    root=args.p8_root
    identity=read(root/"identity.json")
    need(sha(root/"gate.json")==P8_GATE and sha(root/"identity.json")==gate["p8_identity_sha256"]
         and identity["execution_id"]=="W2-SMALL-R1-P8" and identity["gate_sha256"]==P8_GATE
         and identity["teacher_sha256"]==TEACHER and identity["fit_tape_sha256"]==TAPE,
         "Original peer-local pilot identity or original teacher differs.")
    roster=read(args.roster)["pilot"][:2]
    init_witness=read(args.initialization)["rows"][:2]
    need([r["master_seed"] for r in roster]==[r["master_seed"] for r in init_witness]==list(SEEDS),
         "The source-selected first two original seeds differ.")
    need(gate["original_checkpoint_sha256"]==CHECKPOINTS and gate["original_pair_seal_sha256"]==PAIR_SEALS,
         "Original checkpoint grant differs from the independent bound metadata.")
    results=[]
    for row,witness in zip(roster,init_witness,strict=True):
        seed=row["master_seed"]
        pair=root/"escrow"/f"seed-{seed}"
        seal=read(pair/"seal.json")
        needed=gate["original_pair_seal_sha256"][str(seed)]
        need(sha(pair/"seal.json")==needed,"Original pair seal differs.")
        cold=read(pair/"initial-state.json")
        need(sha(pair/"initial-state.json")==seal["paired_initial_state_sha256"]
             and cold["student_initialization_sha256"]==seal["initialization_sha256"]==witness["native_student_tensor_sha256"]
             and cold["rng"]["cpu"]==witness["native_cpu_rng_sha256_after_paired_dropout_seed"]
             and (cold["seed"],cold["initialization_seed"],cold["dropout_seed"])==
                 (row["master_seed"],row["initialization_seed"],row["dropout_seed"]),
             "Cold historical actor, RNG receipt or paired seal differs.")
        arms={}
        for arm in ARMS:
            label=f"seed-{seed}/{arm}"
            home=pair/arm
            # Complete.json is the score-free training/ownership/byte receipt.
            # The endpoint or article files and their values are deliberately not opened.
            report=read(home/"complete.json")
            physical=home/"student.latest.pt"
            need(sha(home/"complete.json")==seal["arm_complete_sha256"][arm]
                 and report["label"]==label and report["seed"]==seed and report["arm"]==arm
                 and report["scientific_updates"]==127 and report["owned_training_targets"]==32976
                 and report["teacher_sha256"]==TEACHER and report["fit_tape_sha256"]==TAPE
                 and report["checkpoint_sha256"]==gate["original_checkpoint_sha256"][label]
                 and physical.stat().st_size==report["checkpoint_bytes"]==364171867,
                 "Original fitted checkpoint or native dose differs.")
            arms[arm]=(report,physical)
        results.append((row,cold,arms))
    return identity,results


def actual_actor(args,gate,util,helper,original):
    gpu=util.verify_physical_gpu(args,helper,gate)
    base,_,_,_,_,native=helper.load_native(args.base_root)
    runtime=helper.bind(args,base,gpu)
    hardware={k:gpu["selected"][k] for k in ("name","driver_version","memory.total","compute_cap")}
    hardware["fingerprint_sha256"]=util.gpu_fingerprint(gpu["selected"])
    runtime["gpu"]=hardware
    need(all(runtime[k]==original["runtime"][k] for k in
             ("torch","torch_cuda_build","transformers","tokenizers","tf32_matmul","tf32_cudnn",
              "deterministic_algorithms","logical_cpu","matmul_precision")),"Native numeric environment differs.")
    args.device="cuda"
    root=args.base_root
    reg=read(root/"configs/experiments/base002_registration.json")
    design=read(root/reg["design_path"])
    teacher,tokenizer,origin,cfg,device=base.model_inputs(
        args,args.input_root/helper.MODEL/"model",args.input_root/helper.LANG,reg)
    need(base.model_digest(teacher)==TEACHER and cfg.n_layer==6 and cfg.n_embd==384 and cfg.n_head==6,
         "Pinned teacher or original student architecture differs.")
    token_docs,_,fit=base.load_lane(args.input_root/helper.LEDGER,"train",tokenizer,vocab=cfg.vocab_size)
    batches,tape,_=util.training_tape(token_docs,reg,127)
    witness=read(args.fit_witness)["steps"]
    need(len(batches)==len(tape)==len(witness)==127 and base.digest(tape)==TAPE
         and all(base.digest(rows)==w["batch_sha256"] and sum(b.owned for b in batch)==w["owned_targets"]
                 for batch,rows,w in zip(batches,tape,witness,strict=True))
         and tuple((witness[i-1]["step"],witness[i-1]["owned_targets"],witness[i-1]["pair_occurrences"])
                   for i in ANCHORS)==tuple((i,count,4) for i,count in zip(ANCHORS,OWNED,strict=True)),
         "Shared fitting tape, registered anchor owners or graph changed.")
    exact=module(args.exact_route,"p8_grad_historical_kernel")
    treatment,objective,kernel=exact.bind(native,args.objective,args.route)
    observer=module(args.amp_observer,"p8_grad_native_state")
    return (base,teacher,cfg,device,reg,design["trial_policy"],batches,witness,native,
            treatment,objective,observer),{"runtime":runtime,"teacher":origin,"fit_payload_sha256":fit["payload_sha256"],
                                          "kernel":kernel,"device":hardware}


def restore(base,observer,reg,seed,device,cfg,cold,source,identity_hash):
    torch=base.torch
    student=base.initialized_student(reg["study_id"],seed,cfg,device)
    initial_digest=base.model_digest(student)
    need(initial_digest==cold["student_initialization_sha256"],"Native fresh constructor no longer matches recorded cold pilot.")
    optimizer=torch.optim.AdamW(student.parameters(),**base.ADAMW)
    torch.manual_seed(cold["dropout_seed"])
    if source is None:
        rng=observer.rng_state(torch,device)
        need(observer.rng_hashes(rng)==cold["rng"] and not optimizer.state,"Cold paired seed or new optimizer differs.")
        expected_steps=0
        amp=torch.amp.GradScaler("cuda",enabled=True).state_dict()
        need(amp==cold["initial_amp"],"Initial GradScaler recipe differs.")
        checkpoint=None
    else:
        report,path=source
        checkpoint=sha(path)
        need(checkpoint==report["checkpoint_sha256"],"Authentic peer checkpoint byte hash differs.")
        saved=torch.load(path,map_location="cpu",weights_only=True)
        need(saved["identity_sha256"]==identity_hash and saved["label"]==report["label"]
             and saved["step"]==127 and saved["owned"]==32976 and saved["skips"]==report["verified_amp_skips"]
             and saved["physical_attempts"]==report["physical_attempts"]
             and saved["physical_targets"]==report["physical_training_target_presentations"],
             "Checkpoint payload belongs to another state or different dose.")
        student.load_state_dict(saved["student"],strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        rng=(saved["cpu_rng"],saved["cuda_rng"])
        amp=saved["amp"]
        expected_steps=127
        need(base.model_digest(student)==report["final_student_sha256"] and len(optimizer.state)==76,
             "Authenticated checkpoint model or Adam tensor coverage differs.")
    current=base.model_digest(student)
    name,=optimizer.param_groups
    need(all(name[k]==v for k,v in base.ADAMW.items()) and name["decoupled_weight_decay"] is True
         and not name["amsgrad"] and not name["maximize"] and not name["capturable"] and not name["differentiable"]
         and name["fused"] is None and name["foreach"] is None,
         "Terminal AdamW options differ from the registered native no-clip path.")
    params=list(student.named_parameters())
    need(len(params)==76 and sum(p.numel() for _,p in params)==30339456
         and {id(p) for _,p in params}=={id(p) for p in name["params"]}
         and student.get_input_embeddings().weight is student.get_output_embeddings().weight,
         "A named or tied parameter is missing.")
    need(all(state[k].shape==p.shape and state[k].dtype==p.dtype and state[k].device==p.device
             for p,state in optimizer.state.items() for k in ("exp_avg","exp_avg_sq")),
         "Recovered Adam moments differ in native shape, dtype, device or coverage.")
    need(set(observer.signature(torch,student,optimizer)[0])=={expected_steps}
         and bool(amp) and math.isfinite(amp["scale"]) and amp["scale"]>0 and rng[1] is not None,
         "Partial moment counters, absent RNG or invalid scaler.")
    present={"completed_adam_updates":expected_steps,"counterfactual_adam_step":expected_steps+1,
             "state_sha256":current,"checkpoint_sha256":checkpoint,"optimizer_state_sha256":observer.optimizer_sha(torch,optimizer),
             "param_group":{k:v for k,v in name.items() if k!="params"},"no_gradient_clipping":True,
             "rng_sha256":observer.rng_hashes(rng),"amp":amp,"unique_tensors":len(params),"unique_parameters":30339456,
             "named_parameter_names":[n for n,_ in params],"tied_alias":["transformer.wte.weight","lm_head.weight"]}
    return student,optimizer,amp,rng,present


def aggregate(rows):
    need(len(rows)==len(ANCHORS),"Only complete four-anchor states have summaries.")
    functions={
        "gradient_grams":("ordinary_l2","weighted_relation_l2","weighted_relation_to_ordinary","ordinary_relation_cosine",
                          "combined_relative_change","direct_minus_composed_l2","combined_equals_ordinary_on_relation_coords"),
        "fp32_rounded_counterfactual_adamw_displacement_grams":
            ("ordinary_l2","combined_minus_ordinary_l2","combined_relative_change","ordinary_combined_cosine")
    }
    out={}
    for section,fields in functions.items():
        for key in fields:
            values=[row[section]["all_unique_parameters"].get(key) for row in rows if row[section] is not None]
            valid=[v for v in values if v is not None]
            out[f"{section}/{key}"]={"defined_anchors":len(valid),
                                    "undefined_anchors":len(ANCHORS)-len(valid),
                                    "median":statistics.median(valid) if valid else None,
                                    "range":[min(valid),max(valid)] if valid else None}
    return out


def execute(args,util,helper,inputs,source,gate,gate_sha,started):
    root=args.output
    (root/"gate.json").write_bytes(args.gate.read_bytes())
    checks=0
    physical_owned=0
    edge_attempts=0
    status="failed"
    errors=None
    def guard():
        if time.monotonic()-started>=WALL-DRAIN or (args.stop_file and args.stop_file.exists()):
            raise util.Paused("Read-only diagnostic drain boundary reached.")
        need(checks<=24,"Paired probe quota exceeded.")
    try:
        util.append(root/"meter.jsonl",{"event":"measure_begin","utc":util.utc(),"pid":os.getpid(),"gate_sha256":gate_sha,
                    "outer_cap_s":WALL,"prior_wave_outer_gpu_s":gate["prior_wave_outer_gpu_s"]})
        original,sources=verified_p8(args,gate)
        actor,runtime=actual_actor(args,gate,util,helper,original)
        from probe import paired_probe
        base,teacher,cfg,device,reg,policy,batches,witness,native,treatment,objective,observer=actor
        torch=base.torch
        helper.write_json(root/"identity.json",{"execution_id":ID,"gate_sha256":gate_sha,"referenced_p8_gate_sha256":P8_GATE,
                          "fit_tape_sha256":TAPE,"one_based_anchors":ANCHORS,"source_sha256":source,"inputs":inputs,
                          "runtime":runtime,"seeds":SEEDS,"states":STATES,"argv":[sys.executable,*sys.argv]})
        for row,cold,arms in sources:
            seed=row["master_seed"]
            for state in STATES:
                guard()
                held=arms.get(state)
                student,optimizer,amp,rng,receipt=restore(base,observer,reg,seed,device,cfg,cold,held,gate["p8_identity_sha256"])
                helper.write_json(root/f"state-{seed}-{state}.json",receipt)
                initial_state=observer.signature(torch,student,optimizer)
                original_rng=observer.rng_hashes(observer.rng_state(torch,device))
                kd=base.resolve_trial(policy,"trial","utility","ordinary_kd",3,seed)
                need((kd.temperature,kd.beta,kd.relation_coefficient)==(2,.5,0),"Native base recipe changed.")
                state_rows=[]
                for step in ANCHORS:
                    guard()
                    expected=witness[step-1]
                    tag=root/f"probe-{seed}-{state}-{step:03}.json"
                    util.append(root/"meter.jsonl",{"event":"paired_backprop_precharge","index":checks+1,"seed":seed,
                          "state":state,"step_one_based":step,"owned_targets_per_route":expected["owned_targets"],
                          "physical_full_batch_presentations":2,"applied_updates":0,"utc":util.utc()})
                    physical_owned+=2*expected["owned_targets"]
                    edge_attempts+=expected["pair_occurrences"]
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    stage=time.monotonic()
                    report=paired_probe(base,observer,native,treatment,objective,teacher,student,optimizer,amp,rng,batches[step-1],
                                        cfg,reg,kd,expected)
                    torch.cuda.synchronize(device)
                    need(initial_state==observer.signature(torch,student,optimizer)
                         and original_rng==observer.rng_hashes(observer.rng_state(torch,device)),
                         "Replay changed the shared baseline or caller RNG.")
                    helper.write_json(tag,{"seed":seed,"state":state,"step_one_based":step,"witness":expected,"applied_updates":0,
                          "curve_seconds":time.monotonic()-stage,"peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                          "peak_reserved_bytes":torch.cuda.max_memory_reserved(device),"ordinary_trial":asdict(kd),**report})
                    state_rows.append(report)
                    checks+=1
                    util.append(root/"meter.jsonl",{"event":"paired_backprop_complete","index":checks,"utc":util.utc(),
                          "sha256":sha(tag),"applied_updates":0})
                    print(json.dumps({"event":"pair_complete","count":checks,"pid":os.getpid()}),flush=True)
                helper.write_json(root/f"summary-{seed}-{state}.json",{"seed":seed,"state":state,
                                  "anchors":ANCHORS,"full_parameter_four_anchor_statistics":aggregate(state_rows)})
                need(base.model_digest(student)==receipt["state_sha256"]
                     and observer.optimizer_sha(torch,optimizer)==receipt["optimizer_state_sha256"]
                     and (held is None or sha(held[1])==receipt["checkpoint_sha256"]),
                     "A live actor or original checkpoint was modified.")
                del student,optimizer
        need(checks==24 and physical_owned==13044 and edge_attempts==96 and base.model_digest(teacher)==TEACHER,
             "A paired anchor, registered fitting presentation or frozen teacher changed.")
        status="complete"
    except util.Paused as e:
        status="partial"
        errors=str(e)
    except Exception:
        errors=traceback.format_exc()
    finally:
        actual={"execution_id":ID,"status":status,"pid":os.getpid(),"gate_sha256":gate_sha,"paired_probes":checks,
                "physical_fit_target_presentations_precharged":physical_owned,"paired_owner_presentations":physical_owned//2,
                "ordered_auxiliary_occurrences_precharged":edge_attempts,"applied_updates":0,
                "development_evaluations":0,"development_scores_read":0,"duration_native_s":time.monotonic()-started,
                "source_sha256":source,"finished_utc":util.utc(),"error":errors}
        helper.write_json(root/"terminal.json",actual)
        util.append(root/"meter.jsonl",{"event":"terminal","status":status,"utc":util.utc(),"paired_probes":checks,
                                        "elapsed_seconds":actual["duration_native_s"]})
    return 0 if status=="complete" else 1


ARGS=("base-root","input-root","utility-root","efficiency-runner","exact-route","objective","route","amp-observer",
      "fit-witness","roster","initialization","registration","p8-root","output","gate","independent-review")


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("describe","verify","gpu"),required=True)
    for key in (*ARGS,"stop-file"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--gate-sha256")
    p.add_argument("--owner-id")
    p.add_argument("--cpu-core",type=int,default=4)
    p.set_defaults(device_policy="rtx4070-laptop")
    args=p.parse_args()
    if args.mode=="describe":
        print(json.dumps({"execution_id":ID,"seeds":SEEDS,"states":STATES,"steps":ANCHORS,"hard_outer_s":WALL,
                          "paired_probes":24,"optimizer_steps":0,"development_scoring":False}))
        return 0
    no_gpu=("p8-root","output","gate","independent-review")
    if any(getattr(args,key.replace("-","_")) is None for key in ARGS if args.mode=="gpu" or key not in no_gpu):
        p.error("Required immutable inputs or gate are absent.")
    util,helper,inputs,source=prepare(args)
    if args.mode=="verify":
        print(json.dumps({"execution_id":ID,"source_sha256":source,"fit_input_members":len(inputs["fit_input_members"]),
                          "metadata_verified_without_cuda":True}))
        return 0
    if not args.gate_sha256 or not args.owner_id:
        p.error("Expected positive native physical gate and owner.")
    gate,gate_sha=gate_for(args,util,source)
    need(not args.output.is_relative_to(args.p8_root) and not args.p8_root.is_relative_to(args.output),
         "Probe output must be isolated from the original pilot.")
    with util.lock(args.output.parent/".eff-family-remote-gpu.lock"):
        args.output.mkdir(exist_ok=True)
        with util.lock(args.output/".fit-only-gradient.lock"):
            need(not any((args.output/f).exists() for f in ("gate.json","meter.jsonl","terminal.json")),
                 "This one approved gradient invocation has already been charged.")
            return execute(args,util,helper,inputs,source,gate,gate_sha,started)


if __name__=="__main__":
    raise SystemExit(main())
