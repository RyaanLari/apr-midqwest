"""Resolve or replay precisely the four registered Milestone 1 WikiText-2 fits."""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

BASE_PIN="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
EXPERIMENT="wikitext2-4080-four-v1"
FALLBACK=EXPERIMENT+"-gtx1650-fallback-r1"
DESKTOP_DEVICE="NVIDIA GeForce RTX 4080"
FALLBACK_DEVICE="NVIDIA GeForce GTX 1650 with Max-Q Design"
FALLBACK_GPU_UUID="GPU-260a59b4-c537-7d9d-7638-5e9a05c3d194"
FALLBACK_DRIVER="546.29"
TRANSFER="136f14fc143549c96b63ed0e7942581c57a29d0f"
PREVIOUS_RETURN="649ffa7bbcd17a4c73b4b39adb714b9ae8122650"
INPUT_RELEASE="cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
INPUT_MANIFEST_SHA="58672e71549248b1f4caf570611cbe6bfae2ff27dde8cf9e0822f3a90abe1c40"
CAL_INPUTS_SHA="837f3f6d27b13b1112adbc84043464743b99b3a187ecd3a57ed9995ceb69790f"
CAL_RECEIPT_SHA="0372a67cd3c95453589c719e04c5f79411ed4b52db79e93bf32d30121ffccbee"
TEACHER_TENSOR_SHA="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
RELEASE="7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9"
FIT_PAYLOAD="07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91"
DEV_PAYLOAD="013deee580903b18f8360892026a7f64b5bd1a2abf187eaeccdf042697bb58ee"
DEV_OWNERS="4fceb36804ff38c7b0429c2c50556a247677d3a8ed3a1801468188c02f33d600"
SEEDS=(104729,104759)
ARMS=(("ordinary_kd",3),("trig_r1",0))
NATIVE_REG="configs/experiments/base002_registration.json"
EXEC="configs/experiments/base002_language_execution.json"
NATIVE_DRIVER="scripts/run_comparative_language.py"
TRAIN_TAPES={104729:("d1aa7aa48c27d5069a8e93afee940cfaf2c6941166e95bd856e8ca57ab910d6e",32812),
             104759:("efed467e98fe96d0d0cb2b2ed56b009ab170d055ab7208e5884511d39cf6a6ac",32805)}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def git(path,*args):
    return subprocess.check_output(["git","-C",str(path),*args],timeout=30)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def source(root):
    if git(root,"rev-parse","HEAD").decode().strip()!=BASE_PIN or git(root,"status","--porcelain"):
        raise ValueError("Milestone mode uses a clean immutable BASE-002 checkout at de70cf1.")
    selected=git(root,"ls-files","-z","src/qrkd",NATIVE_DRIVER,"scripts/run_language_distillation.py",
                 NATIVE_REG,EXEC,"workstreams/reviewer/proto001/design.json").decode().split("\0")
    hashes={}
    for path in filter(None,selected):
        data=(root/path).read_bytes().replace(b"\r\n",b"\n")
        frozen=git(root,"show",f"{BASE_PIN}:{path}").replace(b"\r\n",b"\n")
        if data!=frozen:
            raise ValueError(f"Immutable comparative file changed: {path}")
        hashes[path]=hashlib.sha256(frozen).hexdigest()
    module_name="milestone1_frozen_design"
    spec=importlib.util.spec_from_file_location(module_name,root/"src/qrkd/comparative_design.py")
    module=importlib.util.module_from_spec(spec)
    sys.modules[module_name]=module
    spec.loader.exec_module(module)
    reg=read(root/NATIVE_REG)
    exec_=read(root/EXEC)
    design=read(root/reg["design_path"])
    allowed={(family,slot,seed) for family,slot in ARMS for seed in SEEDS}
    queue=[trial for trial in module.registered_queue(design,"trial")
           if (trial.family,trial.slot,trial.seed) in allowed]
    expected=[(family,slot,seed) for family,slot in ARMS for seed in SEEDS]
    if [(t.family,t.slot,t.seed) for t in queue]!=expected or any(t.group!="development" for t in queue):
        raise ValueError("Exact registered four-slot order or group differs.")
    return module,reg,exec_,design,queue,hashes


def plan(api,reg,exec_,queue,hashes):
    rows=[{"job_id":t.id,**asdict(t),"registered_updates":127,
           "registered_train_owned":TRAIN_TAPES[t.seed][1],"registered_dev_owned":129276,
           "schedule_sha256":TRAIN_TAPES[t.seed][0]} for t in queue]
    return {"protocol":"Milestone 1 exact four BASE-002-D1 native development slots",
            "base_source_commit":BASE_PIN,"registered_input_release_sha256":RELEASE,
            "frozen_registration_sha256":api.digest(reg),"frozen_execution_sha256":api.digest(exec_),
            "source_file_content_hashes":hashes,"rows":rows,
            "queue_sha256":api.digest(rows),"required_replay_device":"NVIDIA GeForce RTX 4080",
            "protected_lane_access":False}


def fallback_contract(args,api,queue,qplan):
    """Read the immutable ownership transfer, roster and seven input hashes."""
    campaign=Path(__file__).resolve().parents[3]
    owner=json.loads(git(campaign,"show",f"{TRANSFER}:handoff/wiki4080/FIT-OWNER.json"))
    if (owner["experiment_id"],owner["execution_id"],owner["runner_base"],owner["device"],
        owner["expected_input_commit"],owner["previous_return_commit"],owner["fit_limit"],owner["status"])!=(
        EXPERIMENT,FALLBACK,BASE_PIN,FALLBACK_DEVICE,INPUT_RELEASE,PREVIOUS_RETURN,4,"claimed"):
        raise ValueError("Exclusive fallback custody does not match this execution.")
    prefix="handoff/wiki4080"
    raw=git(campaign,"show",f"{INPUT_RELEASE}:{prefix}/INPUTS-READY.json")
    manifest=json.loads(raw)
    if (hashlib.sha256(raw).hexdigest()!=INPUT_MANIFEST_SHA or len(manifest["members"])!=7
            or manifest["teacher"]["sha256"]!="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"):
        raise ValueError("The seven-file release or pinned teacher differs.")
    roots={
        "spec002-gpt2-checkpoint-20261122T050508Z":args.model.parent,
        "spec002-language-sources-20261122T045645Z":args.language,
        "proto001-wikitext-articles-v2":args.ledger_dir,
    }
    for member in manifest["members"]:
        component,name=member["path"].split("/",1)
        local=roots[component]/name
        if local.stat().st_size!=member["size"] or sha(local)!=member["sha256"]:
            raise ValueError(f"Immutable input failed byte verification: {member['path']}")
    for filename,expected in (("frozen-inputs.json",CAL_INPUTS_SHA),
                              ("training-only-calibration.json",CAL_RECEIPT_SHA)):
        if sha(args.calibration_dir/filename)!=expected:
            raise ValueError(f"Preserved same-device calibration failed byte verification: {filename}")
    original=json.loads(git(campaign,"show",f"{PREVIOUS_RETURN}:{prefix}/results/trial-manifest.json"))
    original_ids=[row["job_id"] for row in original["trials"]]
    lookup={trial.id:trial for trial in queue}
    if len(original_ids)!=4 or set(original_ids)!=set(lookup):
        raise ValueError("Desktop and immutable native trial roster disagree.")
    queue=[lookup[k] for k in original_ids]
    for row,item in zip(original["trials"],queue):
        if row!={"job_id":item.id,**asdict(item)}:
            raise ValueError(f"Frozen native and milestone slot parameters differ for {item.id}.")
    rows={row["job_id"]:row for row in qplan["rows"]}
    qplan["rows"]=[rows[k] for k in original_ids]
    qplan.update(queue_sha256=api.digest(qplan["rows"]),execution_id=FALLBACK,experiment_id=EXPERIMENT,
                 required_replay_device=FALLBACK_DEVICE,ownership_transfer_commit=TRANSFER,
                 expected_input_commit=INPUT_RELEASE,input_manifest_sha256=INPUT_MANIFEST_SHA,
                 verified_members=manifest["members"],teacher_source=manifest["teacher"],
                 calibration_inputs_sha256=CAL_INPUTS_SHA,calibration_receipt_sha256=CAL_RECEIPT_SHA)
    return queue


def fallback_device():
    fields=subprocess.check_output(
        ["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv,noheader,nounits"],
        text=True,timeout=20).strip().splitlines()
    if len(fields)!=1:
        raise RuntimeError("The registered local fallback expects exactly one NVIDIA device.")
    name,uuid,driver,memory=(x.strip() for x in fields[0].split(","))
    if (name,uuid,driver)!=(FALLBACK_DEVICE,FALLBACK_GPU_UUID,FALLBACK_DRIVER):
        raise RuntimeError(f"Fallback calibration device differs: {fields[0]}")
    if subprocess.check_output(
        ["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True,timeout=20).strip():
        raise RuntimeError("A CUDA process already owns the laptop device.")
    return {"name":name,"uuid":uuid,"driver":driver,"total_vram_mib":int(memory)}


@contextmanager
def laptop_gpu_lease(folder):
    import msvcrt
    lock=folder/".rep-base-gpu-custody.lock"
    with lock.open("a+b") as stream:
        if not lock.stat().st_size:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def seal_endpoint(output,trial,receipt):
    """Enforce registered dose and score identity before recording an endpoint seal."""
    if receipt["status"]!="complete":
        return
    dev=receipt["development"]
    directory=output/"trial"/trial.id
    counts=(receipt["steps"],receipt["applied_updates"],receipt["owned_train_tokens"])
    if (counts!=(127,127,TRAIN_TAPES[trial.seed][1])
        or receipt["schedule_sha256"]!=TRAIN_TAPES[trial.seed][0]
        or not dev or dev["owned_key_sha256"]!=DEV_OWNERS
        or sum(item["owned_targets"] for item in dev["documents"])!=129276):
        raise RuntimeError(f"Completed endpoint differs from the registered dose or owners: {trial.id}")
    files=["receipt.json","setup.json","progress.jsonl","student.latest.pt"]
    if (directory/"administrative-pauses.jsonl").exists():
        files.append("administrative-pauses.jsonl")
    seals={name:sha(directory/name) for name in files}
    if seals["student.latest.pt"]!=receipt["checkpoint_sha256"]:
        raise RuntimeError(f"Student checkpoint failed its native archive byte digest: {trial.id}")
    record={"experiment_id":EXPERIMENT,"execution_id":FALLBACK,"job_id":trial.id,"files":seals,
            "initialization_sha256":read(directory/"setup.json")["identity"]["initialization_sha256"],
            "device":receipt["runtime"]["gpu"],"status":"sealed","sealed_at":utc()}
    path=directory/"endpoint-seal.json"
    if path.exists():
        if {k:v for k,v in read(path).items() if k!="sealed_at"}!={k:v for k,v in record.items() if k!="sealed_at"}:
            raise ValueError(f"An existing endpoint seal differs: {trial.id}")
    else:
        with path.open("x",encoding="utf8") as stream:
            json.dump(record,stream,indent=2,allow_nan=False)
            stream.write("\n")


def completed(path,queue):
    rows={}
    known={t.id for t in queue}
    if path.exists() and any(d.is_dir() and d.name not in known for d in path.iterdir()):
        raise ValueError("Replay output already contains trials outside its exact four-job registration.")
    for t in queue:
        file=path/t.id/"receipt.json"
        if file.exists():
            r=read(file)
            if r["trial"]!=asdict(t) or r["job_id"]!=t.id:
                raise ValueError("Terminal receipt is not the registered native slot.")
            rows[t.id]=r
    return rows


def readiness(args,base,native_jobs,reg,execution,design,qplan):
    start,cpu=time.perf_counter(),time.process_time()
    runtime=base.bind_cpu(execution["logical_cpu_by_device"]["cuda"])
    runtime.update({"source_commit":BASE_PIN,"argv":sys.argv,"python":sys.executable,"pid":os.getpid()})
    base.torch.cuda.set_device(0)
    name=base.torch.cuda.get_device_name(0)
    if name!=qplan["required_replay_device"]:
        raise RuntimeError(f"Milestone 1 replay requires {qplan['required_replay_device']}. Observed {name}.")
    base.torch.cuda.set_per_process_memory_fraction(.9,device=0)
    runtime.update(gpu=name,cuda_index=0)
    if sha(args.ledger_dir/"language-manifest.json")!=RELEASE:
        raise ValueError("Use the corrected approved article v2 release.")
    args.device="cuda"
    teacher,tokenizer,origin,config,device=base.model_inputs(args,args.model,args.language,reg)
    origin["verified_upstream_spec002_train_sha256"]=origin.pop("train_sha256")
    origin["verified_upstream_spec002_manifest_sha256"]=origin.pop("manifest_sha256")
    origin.update(teacher_dtype=str(next(teacher.parameters()).dtype),attention=teacher.config._attn_implementation)
    train,train_groups,train_id=base.load_lane(args.ledger_dir,"train",tokenizer,vocab=config.vocab_size)
    schedules={seed:base.schedule_for(train,reg,seed) for seed in SEEDS}
    if (train_id["payload_sha256"]!=FIT_PAYLOAD or
        any((v[1]["schedule_sha256"],v[1]["owned_tokens"])!=TRAIN_TAPES[seed] or v[1]["logical_updates"]!=127
            for seed,v in schedules.items())):
        raise ValueError("The original paired B4 P1 schedule or dose differs.")
    tests=read(args.calibration_dir/"frozen-inputs.json")
    cal_path=args.calibration_dir/"training-only-calibration.json"
    cal=read(cal_path)
    contract={"logical_cpu":runtime["logical_cpu"],"torch":runtime["torch"],"gpu":name,
              "registration_sha256":qplan["frozen_registration_sha256"],
              "execution_sha256":qplan["frozen_execution_sha256"],"source":origin,"train":train_id,
              "paired_schedules":{str(seed):p[1] for seed,p in schedules.items()}}
    if (any(tests[k]!=v for k,v in contract.items()) or tests["source_commit"]!=BASE_PIN
         or cal["device"]!="cuda" or cal["development_scored"] or not cal["losses"]["optimizer_applied"]
         or cal["schedule_sha256"]!=TRAIN_TAPES[104729][0]):
        raise ValueError("A native training-only calibration from the exact device, runtime and release is required.")
    dev,dev_groups,dev_id=base.load_lane(args.ledger_dir,"dev",tokenizer,vocab=config.vocab_size)
    windows,keys=base.development_windows(dev,reg)
    if (set(train)&set(dev) or set(train_groups.values())&set(dev_groups.values()) or dev_id["payload_sha256"]!=DEV_PAYLOAD
            or len(keys)!=129276 or base.digest(keys)!=DEV_OWNERS):
        raise ValueError("Exact development ownership or fit/dev disjointness differs.")
    identity={"study_scope":"Milestone 1 four exact native slots",
              "registration_sha256":contract["registration_sha256"],"execution_sha256":contract["execution_sha256"],
              "device":"cuda","logical_cpu":runtime["logical_cpu"],"gpu":name,"torch":runtime["torch"],"source":origin,
              "teacher_tensor_sha256":base.model_digest(teacher),"fit_payload_sha256":FIT_PAYLOAD,
              "development_payload_sha256":DEV_PAYLOAD,"development_ownership_sha256":DEV_OWNERS,
              "calibration_sha256":sha(cal_path),"selected_queue_sha256":qplan["queue_sha256"]}
    if args.local_fallback:
        if (identity["teacher_tensor_sha256"]!=TEACHER_TENSOR_SHA or tests["python"]!=sys.executable
                or cal["source"]!=origin or cal["actual_valid_tokens"]!=319
                or cal["backend_identity"]["max_abs_live_vjp_error"]>1e-11
                or cal["backend_identity"]["max_abs_value_error"]>1e-11):
            raise ValueError("Exact approved laptop calibration's model, runtime or derivative differs.")
        identity.update(experiment_id=EXPERIMENT,execution_id=FALLBACK,ownership_transfer_commit=TRANSFER,
                        input_manifest_sha256=INPUT_MANIFEST_SHA,calibration_inputs_sha256=CAL_INPUTS_SHA)
    path=args.output/"study-identity.json"
    if path.exists() and read(path)!=identity:
        raise ValueError("Resume would change the verified four-slot study identity.")
    if not path.exists():
        base.write_json(path,identity)
        base.write_json(args.output/"registered-queue.json",qplan)
        base.write_json(args.output/"study-manifest.json",{**contract,"development":dev_id,
                        "dev_owned_count":len(keys),"dev_owned_sha256":base.digest(keys),"protected":False})
    base.torch.cuda.synchronize(device)
    prep={"wall_s":time.perf_counter()-start,"cpu_s":time.process_time()-cpu,"runtime":runtime}
    def make_student(seed):
        return base.initialized_student(reg["study_id"],seed,config,device)
    jobs=native_jobs.LanguageJobs(teacher,make_student,train,windows,keys,schedules,identity,
                                   reg,execution,runtime,args.output,config.eos_token_id)
    return jobs,cal,tests,prep


def replay(args,reg,execution,design,queue,qplan,deadline,run_start,run_utc):
    sys.path[:0]=[str(args.base_root/"scripts"),str(args.base_root/"src")]
    import run_comparative_language as base
    from qrkd import comparative_language_jobs as native_jobs
    from qrkd.comparative_vision import append_json
    with ExitStack() as locks:
        if args.local_fallback:
            locks.enter_context(laptop_gpu_lease(args.output.parent))
            gpu=fallback_device()
        locks.enter_context(base._run_lock(args.output))
        if not base.torch.cuda.is_available() or base.torch.cuda.get_device_name(0)!=qplan["required_replay_device"]:
            raise RuntimeError(f"These slots require the registered {qplan['required_replay_device']}.")
        if args.local_fallback:
            launch={"experiment_id":EXPERIMENT,"execution_id":FALLBACK,"ownership_transfer_commit":TRANSFER,
                    "launcher_commit":git(Path(__file__).resolve().parent,"rev-parse","HEAD").decode().strip(),
                    "launcher_sha256":sha(__file__),"runner_base":BASE_PIN,"device":gpu,"pid":os.getpid(),
                    "start_utc":run_utc,"argv":[sys.executable,"-s","-B","-X","utf8",*sys.argv],
                    "cwd":str(Path.cwd()),"queue_sha256":qplan["queue_sha256"],"new_calibration_updates":0}
            append_json(args.output/"launches.jsonl",launch)
            print(json.dumps({"event":"launch",**launch}),flush=True)
        jobs,cal,tests,setup=readiness(args,base,native_jobs,reg,execution,design,qplan)
        history=args.output/"trial-process-cost.jsonl"
        append_json(history,setup)
        prep=[json.loads(row) for row in history.read_text(encoding="utf8").splitlines() if row]
        setup_wall=cal["setup_wall_s"]+cal["measured_active_wall_s"]+math.fsum(row["wall_s"] for row in prep)
        setup_cpu=tests["setup_cpu_s"]+cal["measured_active_cpu_s"]+math.fsum(row["cpu_s"] for row in prep)
        captured=completed(args.output/"trial",queue)
        if args.local_fallback:
            for trial in queue:
                if trial.id in captured:
                    seal_endpoint(args.output,trial,captured[trial.id])
        def snapshot(active=None):
            base.write_json(args.output/"trial-summary.json",{"scheduled":len(queue),"recorded":len(captured),
                "active":active,"rows":[captured[t.id] for t in queue if t.id in captured],
                "common_prep_shared_charge_count":1,"common_wall_s_each_group":setup_wall,
                "common_cpu_s_each_group":setup_cpu,
                "group_cold_wall_s":{"development":setup_wall+math.fsum(x["active_wall_s"] for x in captured.values())},
                "group_cold_cpu_s":{"development":setup_cpu+math.fsum(x["active_cpu_s"] for x in captured.values())}})
        def stop():
            return time.monotonic()>=deadline or (args.stop_file is not None and args.stop_file.exists())
        snapshot()
        segment_started=[]
        for t in queue:
            if t.id in captured:
                continue
            if stop():
                break
            segment_started.append(t.id)
            print(json.dumps({"event":"fit_start","job_id":t.id,"at":utc()}),flush=True)
            receipt=native_jobs.run_language_job(jobs,t,math.inf,stop)
            if args.local_fallback:
                seal_endpoint(args.output,t,receipt)
            print(json.dumps({"event":"fit_stop","job_id":t.id,"at":utc(),"status":receipt["status"],
                              "steps":receipt.get("steps",receipt.get("step")),"wall_s":receipt["active_wall_s"]}),
                  flush=True)
            if receipt["status"]=="administrative_pause":
                snapshot(receipt)
                break
            captured[t.id]=receipt
            snapshot()
            if receipt["status"]!="complete":
                break
        all_complete=len(captured)==4 and all(x["status"]=="complete" for x in captured.values())
        failed=any(r["status"] not in ("complete","administrative_pause") for r in captured.values())
        if args.local_fallback:
            terminal={"experiment_id":EXPERIMENT,"execution_id":FALLBACK,"pid":os.getpid(),
                      "status":"complete" if all_complete else "failed" if failed else "administrative_pause",
                      "exit_code":int(failed),"start_utc":run_utc,"end_utc":utc(),"gpu":gpu,
                      "invocation_all_in_wall_s":time.monotonic()-run_start,"shared_current_setup_wall_s":setup["wall_s"],
                      "historical_reused_calibration_wall_s":cal["setup_wall_s"]+cal["measured_active_wall_s"],
                      "registered_cold_wall_s":setup_wall+math.fsum(r["active_wall_s"] for r in captured.values()),
                      "started_this_invocation":segment_started,"completed":sum(r["status"]=="complete" for r in captured.values()),
                      "queue_sha256":qplan["queue_sha256"],"new_calibration_updates":0}
            append_json(args.output/"segment-exits.jsonl",terminal)
            print(json.dumps({"event":"segment_exit",**terminal}),flush=True)
        return int(failed)


def main():
    run_start,run_utc=time.monotonic(),utc()
    p=argparse.ArgumentParser(description=__doc__)
    select=p.add_mutually_exclusive_group(required=True)
    select.add_argument("--dry-run",action="store_true")
    select.add_argument("--replay",action="store_true")
    select.add_argument("--local-fallback",action="store_true")
    select.add_argument("--check-local-fallback",action="store_true")
    p.add_argument("--base-root",type=Path,required=True)
    for key in ("output","model","language","ledger-dir","calibration-dir","stop-file"):
        p.add_argument(f"--{key}",type=Path)
    p.add_argument("--wall-minutes",type=float)
    args=p.parse_args()
    for field in ("base_root","output","model","language","ledger_dir","calibration_dir","stop_file"):
        value=getattr(args,field)
        if value is not None:
            setattr(args,field,value.resolve())
    training=args.replay or args.local_fallback
    if training and (not all((args.output,args.model,args.language,args.ledger_dir,args.calibration_dir))
                        or args.wall_minutes is None or not 0<args.wall_minutes<=480):
        p.error("Replay requires model/data/calibration/output and an explicit wall allocation of at most 480 minutes.")
    if args.local_fallback or args.check_local_fallback:
        if not all((args.model,args.language,args.ledger_dir,args.calibration_dir)):
            p.error("Fallback input verification requires the model, language, ledger and calibration paths.")
        if args.local_fallback and (args.output!=Path(__file__).resolve().parents[3]/"artifacts"/FALLBACK
                                    or args.stop_file!=args.output/"pause.request"):
            p.error("Use the exact dedicated fallback output name and a cooperative stop-file path.")
    deadline=run_start+args.wall_minutes*60 if training else None
    api,reg,execution,design,queue,hashes=source(args.base_root)
    qplan=plan(api,reg,execution,queue,hashes)
    if args.local_fallback or args.check_local_fallback:
        queue=fallback_contract(args,api,queue,qplan)
    if args.check_local_fallback:
        qplan.update(preflight_only=True,executed_fits=0,cuda_initialized=False,device_probe=fallback_device())
    if args.dry_run or args.check_local_fallback:
        qplan.update(executed_fits=0,dry_run=True,cuda_initialized=False)
        if args.ledger_dir and sha(args.ledger_dir/"language-manifest.json")!=RELEASE:
            raise ValueError("Failed dry-run data release hash check.")
        if args.output:
            with args.output.open("x",encoding="utf8") as f:
                json.dump(qplan,f,indent=2,allow_nan=False)
                f.write("\n")
        else:
            print(json.dumps(qplan,indent=2,allow_nan=False))
        return 0
    args.output.mkdir(parents=True,exist_ok=True)
    return replay(args,reg,execution,design,queue,qplan,deadline,run_start,run_utc)


if __name__=="__main__":
    raise SystemExit(main())
