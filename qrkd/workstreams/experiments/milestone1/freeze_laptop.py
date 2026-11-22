"""Freeze laptop checkpoint identities and timing-only Milestone 1 inventory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["OMP_NUM_THREADS"]="1"
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"workstreams/experiments/rep001"))
from gpu_interleave import running


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def load(p):
    return json.loads(read(p))


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,data):
    with p.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def tail(p):
    return [json.loads(r) for r in read(p).splitlines() if r]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def stable(value):
    """Hash dtype, shape, ordered keys and raw torch tensor values."""
    h=hashlib.sha256()
    def fold(v):
        if torch.is_tensor(v):
            a=v.detach().cpu().contiguous()
            h.update(b"T")
            h.update(repr((str(a.dtype),tuple(a.shape))).encode())
            h.update(a.flatten().view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            h.update(b"D")
            for k in sorted(v,key=lambda k:(str(type(k)),str(k))):
                fold(k)
                fold(v[k])
            h.update(b"}")
        elif isinstance(v,(tuple,list)):
            h.update(b"L")
            for x in v:
                fold(x)
            h.update(b"]")
        else:
            h.update(repr((type(v).__name__,v)).encode())
    fold(value)
    return h.hexdigest()


def src_digest(root,name):
    return hashlib.sha256((root/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def changed_arg(cmd,name,v):
    a=cmd.copy()
    a[a.index(name)+1]=str(v)
    return a


def clone(src,dst,file_list):
    dst.mkdir(parents=True,exist_ok=False)
    for name in file_list:
        f=src/name
        if f.exists():
            shutil.copyfile(f,dst/name)


def inventory_vision(canon):
    study=canon/"artifacts"/"base002-vision-d1-20261122"
    names=[f"{family}__s{slot}__{seed}" for family,slot in (("ordinary_kd",3),("trig_r1",0))
           for seed in (104729,104759)]
    collected=[]
    for phase in ("trial","compute"):
        for key in names:
            for path in sorted((study/phase).glob(f"*__{key}/receipt.json")):
                r=load(path)
                trial=r["trial"]
                dev=r["development"]
                collected.append({"domain":"MNIST","phase":phase,"job":r["job_id"],"trial":trial,
                       "device":"CPU","logical_cpu":r["runtime"]["logical_cpu"],"steps":r["steps"],
                       "development_examples":dev["examples"],"fit_examples":r["steps"]*16,
                       "active_wall_seconds":r["active_wall_s"],"active_cpu_seconds":r["active_cpu_s"],
                       "receipt_sha256":sha(path),"receipt":str(path),"status":r["status"]})
    return collected


def window(args):
    out=args.output
    queue=ROOT/"artifacts"/"rep-001-v1-queue"
    bridge=ROOT/"artifacts"/"rep001-base002-v2-interleave-02"
    base=bridge/"language-c01"
    q=load(queue/"queue_status.json")
    j=load(bridge/"interleave.json")
    by_stage={r["stage"]:r for r in j["stages"]}
    monitor=load(out/"custody-at-disarm.json")
    command=load(out/"pause.request")
    if not (q["pid"]==command["supervisor_pid"]==23688 and q["status"]=="checkpointed" and q["exit_code"]==0
            and monitor["supervisor_pid"]==command["disabled_custody"]==12680 and len(j["stages"])==3
            and all(row["exit_code"]==0 for row in j["stages"])):
        raise ValueError("GPU process/control phase is inconsistent with the cooperative stop.")
    check_pids=(12680,21124,q["pid"],by_stage["vision-resume"]["pid"],by_stage["language-c01"]["pid"],
                by_stage["language-calibrate"]["pid"],23776)
    if any(running(pid) for pid in check_pids):
        raise RuntimeError("One named laptop observer, trainer or launcher is still running.")
    if sha(queue/"pause.request")!=sha(out/"pause.request"):
        raise ValueError("Cooperative stop marker changed since the verified request.")
    gpu_query=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,process_name,used_gpu_memory",
                                     "--format=csv,noheader"],text=True,timeout=15).strip()
    gpu_identity=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version",
                                     "--format=csv,noheader"],text=True,timeout=15).strip()
    if gpu_query:
        raise RuntimeError("Laptop accelerator still reports compute-process rows.")

    rep_visit=[v for v in q["visited"] if v["status"]=="checkpointed"]
    if len(rep_visit)!=1:
        raise ValueError("Expected the single known partial REP slot.")
    rep_id=rep_visit[0]["trial_id"]
    location=queue/rep_id
    snapshot=out/"rep-partial"
    clone(location,snapshot,("checkpoint_latest.pt","status.json","manifest.json","dataset.json","epochs.json",
                              "segments.jsonl","resolved_config.json","cached_equivalence.json"))
    final=load(snapshot/"manifest.json")
    ckpt=snapshot/"checkpoint_latest.pt"
    if sha(ckpt)!=final["artifacts_sha256"][ckpt.name]:
        raise ValueError("REP checkpoint digest changed.")
    content=torch.load(ckpt,map_location="cpu",weights_only=True)
    if content["step"]!=load(snapshot/"status.json")["completed_step"] or content["identity"]["sources"]!=q["sources"]:
        raise ValueError("REP saved optimizer/data identity differs from its closing receipt.")
    if any(src_digest(ROOT,k)!=v for k,v in q["sources"].items()):
        raise ValueError("Previously executing REP sources changed since registration.")
    rep_steps=sorted(int(v["step"]) for v in content["optimizer"]["state"].values())
    if len(rep_steps)==0 or any(k!=content["step"] for k in rep_steps):
        raise ValueError("The saved optimizer is not at the native partial update count.")
    elapsed_rep=j["rep_prior_wall_seconds"]+q["wall_seconds"]
    remaining_s=480*60-elapsed_rep
    resume_rep=changed_arg(by_stage["vision-resume"]["argv"],"--wall-minutes",remaining_s/60)
    rep_record={"root":str(queue),"pending_trial":rep_id,"step":content["step"],
                "completed_epochs":len(content["history"]),"draw_sha256":content["draw_digest"],
                "order_cursor":content["batch_order"]["cursor"],"order_epoch":content["batch_order"]["epoch"],
                "optimizer_step_values":rep_steps,"optimizer_content_sha256":stable(content["optimizer"]),
                "model_content_sha256":stable(content["model"]),"rng_content_sha256":stable(content["rng"]),
                "batch_order_content_sha256":stable(content["batch_order"]),"checkpoint_sha256":sha(ckpt),
                "checkpoint":str(ckpt.resolve()),"initial":content["initial_fingerprint"],
                "identity":content["identity"],"registered_trial_budget_minutes":480,
                "charged_segment_wall_s":[j["rep_prior_wall_seconds"],q["wall_seconds"]],
                "charged_total_wall_s":elapsed_rep,"remaining_charged_budget_s":remaining_s,
                "second_active_process_outer_wall_s":by_stage["vision-resume"]["wall_seconds"],
                "resume_cwd":by_stage["vision-resume"]["cwd"],"resume_argv":resume_rep,
                "resume_required_existing_marker":str((queue/"pause.request").resolve())}
    del content
    finishes=[]
    final_dir=out/"rep-completed-receipts"
    final_dir.mkdir()
    for v in q["visited"]:
        if v["status"]!="succeeded":
            continue
        loc=queue/v["trial_id"]
        clone(loc,final_dir/v["trial_id"],("manifest.json","status.json","epochs.json","resolved_config.json","segments.jsonl"))
        m=load(loc/"manifest.json")
        if m["status"]!="succeeded":
            raise ValueError("A reported completed REP slot is missing its terminal source evidence.")
        finishes.append({"trial":v["trial_id"],"completed_step":m["details"]["completed_step"],
                         "manifest":str(loc/"manifest.json"),"manifest_sha256":sha(loc/"manifest.json"),
                         "final_model":m["details"]["final_checkpoint"]})
    rep_record["completed_trials"]=finishes

    r1="trial__development__dense_fidelity_r1__s2__104759"
    base_part=base/"trial"/r1
    dst=out/"w2-partial"
    clone(base_part,dst,("student.latest.pt","administrative-pauses.jsonl","progress.jsonl","setup.json"))
    old=tail(dst/"administrative-pauses.jsonl")[-1]
    expected="0982649d646c8266a6ad8c6ffe81217a846d05ab546512adbfbe75ae3b4f4634"
    wck=dst/"student.latest.pt"
    if sha(wck)!=expected:
        raise ValueError("W2 paused checkpoint differs from the independently verified archive.")
    part=torch.load(wck,map_location="cpu",weights_only=True)
    if not (part["step"]==old["step"]==84 and part["owned_tokens"]==old["owned_train_tokens"]==21715
            and part["applied_updates"]==84 and
            json.dumps(part["identity"],sort_keys=True,allow_nan=False)==
            json.dumps(load(dst/"setup.json")["identity"],sort_keys=True,allow_nan=False)):
        raise ValueError("Paused W2 checkpoint does not match the declared study/tape identity.")
    schedule=load(base/"study-manifest.json")["paired_schedules"]["104759"]
    if (schedule["schedule_sha256"]!=part["identity"]["schedule_sha256"] or schedule["logical_updates"]!=127):
        raise ValueError("Paused W2 token dose or ordered tape changed.")
    old_code=Path(by_stage["language-c01"]["cwd"])
    source_sha=subprocess.check_output(["git","-C",str(old_code),"rev-parse","HEAD"],text=True,timeout=20).strip()
    if source_sha!=old["runtime"]["source_commit"] or subprocess.check_output(
        ["git","-C",str(old_code),"status","--porcelain"],timeout=20):
        raise ValueError("W2 exact original source checkout changed.")
    for path in ("study-identity.json","study-manifest.json","registered-queues.json","trial-process-cost.jsonl"):
        shutil.copyfile(base/path,out/("w2-"+path))
    shutil.copyfile(base/"trial"/"summary.json",out/"w2-original-summary.json")
    terminal=out/"w2-completed-receipts"
    terminal.mkdir()
    seen=[]
    for p in sorted((base/"trial").glob("*/receipt.json")):
        r=load(p)
        d=r["development"]
        clone(p.parent,terminal/p.parent.name,("receipt.json","setup.json","progress.jsonl","administrative-pauses.jsonl"))
        seen.append({"job":r["job_id"],"family":r["trial"]["family"],"slot":r["trial"]["slot"],"seed":r["trial"]["seed"],
            "steps":r["steps"],"applied_updates":r["applied_updates"],"train_owned":r["owned_train_tokens"],
            "development_owned":d["valid_tokens"] if d else None,"gpu":r["runtime"]["gpu"],
            "active_wall_seconds":r["active_wall_s"],"active_cpu_seconds":r["active_cpu_s"],
            "status":r["status"],"receipt":str(p),"receipt_sha256":sha(p),"checkpoint_sha256":r["checkpoint_sha256"]})
    if len(seen)!=11:
        raise ValueError("W2 original terminal stage changed after disarm.")
    refs=[]
    for family in sorted({r["family"] for r in seen}):
        f=[r["active_wall_seconds"] for r in seen if r["status"]=="complete" and r["family"]==family]
        refs.append({"family":family,"complete_count":len(f),"wall_s_min":min(f),"wall_s_max":max(f),
                     "wall_s_median":statistics.median(f),"evaluation_included":True})
    ref=load(bridge/"language-calibration"/"training-only-calibration.json")
    resume=changed_arg(by_stage["language-c01"]["argv"],"--max-new-jobs",24-len(seen))
    resume=changed_arg(resume,"--wall-minutes",90)
    w2_record={"root":str(base),"source":source_sha,"source_file_hashes":j["base_file_sha256"],
               "paused_trial":r1,"checkpoint":str(wck.resolve()),"checkpoint_sha256":expected,
               "model_content_sha256":stable(part["student"]),"optimizer_content_sha256":stable(part["optimizer"]),
               "scaler_content_sha256":stable(part["scaler"]),"setup_sha256":sha(dst/"setup.json"),
               "identity":part["identity"],"applied_updates":part["applied_updates"],"paused_step":84,
               "owned_train_targets":21715,"remaining_updates":127-84,
               "full_dose_owned_targets":schedule["owned_tokens"],"remaining_train_targets":schedule["owned_tokens"]-21715,
               "completed_slots":len(seen),"remaining_first_24_terminal":24-len(seen),
               "paused_run_active_wall_s":old["active_wall_s"],"paused_run_active_cpu_s":old["active_cpu_s"],
               "calibration_outer_wall_s":by_stage["language-calibrate"]["wall_seconds"],
               "stage_actual_outer_wall_s":by_stage["language-c01"]["wall_seconds"],
               "whole_first_block_outer_wall_s":j["language_segment_wall_seconds"],
               "lifetime_process_preparation":tail(base/"trial-process-cost.jsonl"),
               "remaining_authorized_laptop_gpu_seconds":0,"resume_reference_argv":resume,
               "resume_reference_cwd":str(old_code),"completed_trials":seen,"timing_reference":refs,
               "calibration":{"owned_targets":ref["actual_valid_tokens"],"wall_s":ref["update_wall_s"],
                              "train_only_projected_per_127":ref["projected_per_trial_update_wall_s"],"scope":"laptop GTX only"}}
    del part
    vision=inventory_vision(args.canonical)
    explicit={"ordinary_kd_slot3":False,"trig_r1_slot0":False}
    for r in seen:
        if r["seed"] in (104729,104759):
            if r["family"]=="ordinary_kd" and r["slot"]==3:
                explicit["ordinary_kd_slot3"]=True
            if r["family"]=="trig_r1" and r["slot"]==0:
                explicit["trig_r1_slot0"]=True
    shutil.copyfile(queue/"queue_status.json",out/"rep-exit.json")
    shutil.copyfile(queue/"queue_events.jsonl",out/"rep-queue-events.jsonl")
    shutil.copyfile(bridge/"interleave.json",out/"bridge-exit.json")
    shutil.copyfile(bridge/"vision-resume.log",out/"rep-vision-resume.log")
    devices={"nvidia_smi_compute_rows":gpu_query,"nvidia_smi_device":gpu_identity,
             "inspected_pids_absent":list(check_pids),"observer_terminal":"stopped",
             "laptop_demo_fits":0,"demo_device":"RTX 4080","pause_marker_retained":True,
             "live_rep_sources_preserved":True}
    write(out/"record.json",{"task":"Milestone 1 laptop device custody","recorded_utc":now(),"devices":devices,
                       "interleave_terminal":j["stages"],"rep":rep_record,"w2":w2_record,
                       "inventory":{"requested_w2_slots_present":explicit,"mnist_slots":vision},
                       "executable":sys.executable,"executable_sha256":sha(Path(sys.executable)),
                       "host_base_executable":sys._base_executable,"torch":str(torch.__version__)})
    write(out/"files.json",{"digests":{f.relative_to(out).as_posix():sha(f) for f in sorted(out.rglob("*")) if f.is_file()}})
    print(f"laptop idle. Partial REP {rep_id} update {rep_record['step']}, W2 {r1} at update 84.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--canonical",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    window(args)


if __name__=="__main__":
    main()
