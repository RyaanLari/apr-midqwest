"""Read-only witness for the first elapsed-time REP-to-BASE rotation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def lines(path):
    # Ignore only an in-flight last record. Its writer appends a newline.
    text=path.read_text(encoding="utf-8")
    return [json.loads(row) for row in text.rsplit("\n",1)[0].splitlines() if row] if "\n" in text else []


def event(journal,key):
    return next((row for row in journal["events"] if row.get("event")==key),None)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def watch(custody,timeout):
    bound=time.monotonic()+timeout
    prior=None
    while time.monotonic()<bound:
        j=read(custody)
        failure=event(j,"custody_error")
        if failure is not None:
            raise RuntimeError(failure["error"])
        previous=event(j,"observe_active_rep")
        request=event(j,"rep_pause_requested")
        closed=event(j,"rep_exit")
        base=next((row for row in j["events"] if row.get("stage")=="base-c01-turn-02"),None)
        if previous and request and closed and base:
            if prior is None:
                print(f"REP closed writer={closed['pid']} and BASE launched wrapper={base['pid']}",flush=True)
                prior=base["pid"]
            args=base["argv"]
            study=Path(args[args.index("--output")+1])
            proc=lines(study/"trial-process-cost.jsonl")
            training=proc[-1]["runtime"]
            if training["pid"]!=previous["last_base_writer_pid"]:
                break
        time.sleep(6)
    else:
        raise TimeoutError("The expected named REP-to-BASE custody transition is pending.")
    if closed["status"] not in ("checkpointed","succeeded") or closed["exit_code"]!=0:
        raise ValueError("REP switch without definitive trainer exit.")
    rep_source=Path(closed["exit_snapshot"])
    rep=read(rep_source/"queue_status.json")
    if rep["pid"]!=request["pid"] or closed["pid"]!=request["pid"]:
        raise ValueError("REP cooperative marker, actual writer and exit registry differ.")
    archived=custody.parent/f"base-after-{previous['last_base_writer_pid']}"
    partials=list(archived.glob("trial__*/administrative-pauses.jsonl"))
    if len(partials)!=1:
        raise ValueError("Expected one preserved interrupted BASE slot.")
    partial=partials[0].parent
    pause=lines(partials[0])[-1]
    plan=read(partial/"setup.json")["identity"]
    expected_ckpt=previous["base_snapshot_sha256"][f"{partial.name}/student.latest.pt"]
    old_step=pause["step"]
    old_tokens=pause["owned_train_tokens"]
    if (old_step, old_tokens)!=(84,21715):
        raise ValueError("Unexpected first BASE continuation workload.")
    if sha(study/("trial/"+partial.name)/"setup.json")!=sha(partial/"setup.json"):
        raise ValueError("The BASE resume setup identity changed.")
    progress=study/"trial"/partial.name/"progress.jsonl"
    while time.monotonic()<bound:
        rows=lines(progress)
        resumed=next((r for r in rows if r["step"]>old_step),None)
        if resumed is not None:
            break
        time.sleep(4)
    else:
        raise TimeoutError("No true post-checkpoint update recorded in the BASE continuation.")
    seeds=read(study/"study-manifest.json")["paired_schedules"]
    schedule=seeds[str(plan["trial"]["seed"])]
    planned=schedule["scheduled_windows"][old_step]
    delta=sum(x["end"]-x["first_owned"] for x in planned)
    if not (resumed["step"]==old_step+1 and resumed["owned_tokens_so_far"]==old_tokens+delta
            and resumed["result"]["valid_targets"]==delta and plan["schedule_sha256"]==schedule["schedule_sha256"]
            and training["source_commit"]==pause["runtime"]["source_commit"]):
        raise ValueError("Observed BASE continuation differs from the saved slot/tape.")
    started=datetime.fromisoformat(request["productive_from"])
    stopped=datetime.fromisoformat(request["utc"])
    payload={"kind":"registered GPU turnover witness","observed_utc":utc(),
        "custody_supervisor_pid":j["supervisor_pid"],"custody_journal":str(custody),
        "rep_gpu_actual_pid":rep["pid"],"rep_status":rep["status"],"rep_exit":rep["exit_code"],
        "rep_segment_charged_wall_s":rep["wall_seconds"],
        "rep_total_charged_wall_s":previous["prior_rep_charged_wall_seconds"]+rep["wall_seconds"],
        "elapsed_until_request_s":(stopped-started).total_seconds(),
        "rep_exit_registry_sha256":sha(rep_source/"queue_status.json"),"rep_exit_snapshot_sha256":closed["snapshot_sha256"],
        "base_gpu_actual_pid":training["pid"],"base_launcher_pid":base["pid"],"base_launcher":base,
        "base_runtime_source_commit":training["source_commit"],
        "base_initial_held_checkpoint_sha256":expected_ckpt,"base_resume_trial":partial.name,
        "base_saved_step":old_step,"base_observed_next_step":resumed["step"],"base_saved_owned":old_tokens,
        "base_next_owned":resumed["owned_tokens_so_far"],"base_next_update_applied":resumed["result"]["optimizer_applied"],
        "base_schedule_sha256":plan["schedule_sha256"],"base_prior_slot_charged_wall_s":pause["active_wall_s"],
        "base_resume_setup_identity_sha256":sha(partial/"setup.json"),
        "base_study_identity_sha256":sha(study/"study-identity.json"),
        "base_lifetime_process_preparation":[{k:r[k] for k in ("wall_s","cpu_s")} for r in proc],
        "base_preparation_total_wall_s":sum(r["wall_s"] for r in proc),
        "base_preparation_total_cpu_s":sum(r["cpu_s"] for r in proc),
        "read_scope":"only persisted runtime, training ownership and cost telemetry"}
    if payload["base_study_identity_sha256"]!=previous["original_base_identity_sha256"]:
        raise ValueError("The BASE study identity changed on continuation.")
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custody",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--timeout-minutes",type=float,default=70)
    args=parser.parse_args()
    print(f"read_only_pid={os.getpid()} watching={args.custody}",flush=True)
    data=watch(args.custody,args.timeout_minutes*60)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"BASE actual GPU writer={data['base_gpu_actual_pid']} resumed update {data['base_observed_next_step']}, receipt={args.output}",flush=True)


if __name__=="__main__":
    main()
