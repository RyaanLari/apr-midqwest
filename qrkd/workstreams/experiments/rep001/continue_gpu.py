"""Alternate existing REP and first-24 BASE jobs under a single GPU custody lease."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import argparse
import hashlib
import json
import msvcrt
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

from first_block import digest, read
from gpu_interleave import ROOT, git, running, store, utc


@contextmanager
def lease(path):
    with path.open("a+b") as stream:
        if not path.stat().st_size:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def rep_inputs(registry):
    for name,expected in registry["sources"].items():
        observed=hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        if observed!=expected:
            raise ValueError(f"Frozen REP executable hash changed: {name}")


def annotate(journal,output,measurements):
    journal["events"].append({"utc":utc(),**measurements})
    store(output/"custody.json",journal)


def extract(argv,arg):
    return argv[argv.index(arg)+1]


def revise(argv,options):
    result=argv.copy()
    for flag,value in options.items():
        result[result.index(flag)+1]=str(value)
    return result


def start(stage,argv,cwd,out,journal):
    logpath=out/f"{stage}.log"
    log=logpath.open("x",encoding="utf-8")
    try:
        handle=subprocess.Popen(argv,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    finally:
        log.close()
    row={"stage":stage,"pid":handle.pid,"stdout_stderr":str(logpath),"argv":argv,"cwd":str(cwd),
         "started_at":utc()}
    annotate(journal,out,row)
    print(f"{stage} pid={handle.pid} log={logpath}",flush=True)
    return handle,row


def wait_previous(path):
    until=time.monotonic()+20*60
    while time.monotonic()<until:
        current=read(path)
        vision=next((row for row in current["stages"] if row["stage"]=="vision-resume"),None)
        if vision is not None:
            c01=next(row for row in current["stages"] if row["stage"]=="language-c01")
            if "exit_code" not in c01 or running(c01["pid"]):
                raise RuntimeError("The previous BASE writer has no definitive exit.")
            return current,vision,c01
        time.sleep(5)
    raise TimeoutError("Existing bridge did not start its registered REP restoration.")


def trial_active(log):
    try:
        return any(" trial=" in row and " recovery=" in row for row in Path(log).read_text(encoding="utf-8").splitlines())
    except FileNotFoundError:
        return False


def registered_writer(log):
    try:
        first=Path(log).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    match=re.search(r"^pid=(\d+) queue=",first,re.MULTILINE)
    return int(match.group(1)) if match else None


def wait_vision(row,queue,serve_other,quantum_minutes,journal,out,handle=None,prior_clock=None):
    launcher=row["pid"]
    pid=None
    marker=queue/"pause.request"
    registry=queue/"queue_status.json"
    productive=prior_clock
    def live():
        return (handle.poll() is None if handle is not None else running(launcher)) or (pid is not None and running(pid))
    while live():
        if pid is None:
            pid=registered_writer(row["stdout_stderr"])
            if pid is not None:
                if read(registry)["pid"]!=pid:
                    raise ValueError("REP process log and on-disk CUDA writer registry disagree.")
                annotate(journal,out,{"event":"bound_rep_writer","pid":pid,"launcher_pid":launcher,
                                      "inherited_productive_clock":productive.isoformat() if productive else None})
        if pid is not None and productive is None and trial_active(row["stdout_stderr"]):
            # Polling delay is at most one interval. Count useful sequential execution
            # from first real trial, with no score-dependent criterion.
            productive=datetime.now(timezone.utc)
            annotate(journal,out,{"event":"rep_productive_clock","pid":pid,"at":productive.isoformat()})
        if (serve_other and pid is not None and productive is not None and not marker.exists()
                and datetime.now(timezone.utc)>=productive+timedelta(minutes=quantum_minutes)):
            state=read(registry)
            if state["pid"]!=pid or state["status"]!="running":
                raise ValueError("The named REP writer changed before turnover.")
            rep_inputs(state)
            with marker.open("x",encoding="utf-8") as stream:
                json.dump({"supervisor_pid":pid,"requested_at":utc(),"reason":"elapsed registered GPU allocation"},stream)
                stream.write("\n")
            annotate(journal,out,{"event":"rep_pause_requested","pid":pid,"productive_from":productive.isoformat(),
                                  "requested_minutes":quantum_minutes,"stop_marker":str(marker)})
        time.sleep(5)
    if handle is not None:
        handle.wait()
    pid=pid or registered_writer(row["stdout_stderr"])
    state=read(registry)
    if state["pid"]!=pid or state["status"] not in ("succeeded","checkpointed") or state["exit_code"]!=0:
        raise RuntimeError("REP did not report a definitive verified checkpoint or success.")
    destination=out/f"rep-after-{pid}"
    destination.mkdir()
    for leaf in ("queue_status.json","queue_events.jsonl","pause.request"):
        src=queue/leaf
        if src.exists():
            shutil.copyfile(src,destination/leaf)
    for item in state["visited"]:
        if item["status"]!="checkpointed":
            continue
        partial=queue/item["trial_id"]
        target=destination/item["trial_id"]
        target.mkdir()
        for leaf in ("checkpoint_latest.pt","status.json","segments.jsonl","manifest.json","resolved_config.json","epochs.json"):
            if (partial/leaf).exists():
                shutil.copyfile(partial/leaf,target/leaf)
        manifest=read(target/"manifest.json")
        if digest(target/"checkpoint_latest.pt")!=manifest["artifacts_sha256"]["checkpoint_latest.pt"]:
            raise ValueError("Paused REP state did not copy bitwise.")
    annotate(journal,out,{"event":"rep_exit","pid":pid,"status":state["status"],"exit_code":state["exit_code"],
                          "charged_wall_seconds":state["wall_seconds"],"exit_snapshot":str(destination),
                          "snapshot_sha256":{f.relative_to(destination).as_posix():digest(f)
                                             for f in destination.rglob("*") if f.is_file()}})
    return state


def progress(study):
    summary=study/"trial"/"summary.json"
    payload=read(summary)
    count=payload["recorded"]
    if not 0<=count<=24 or count!=len(payload["jobs"]):
        raise ValueError("This custody slot authorizes only the existing C01 first 24 slots.")
    return summary,payload


def wait_base(handle, stage, marker, seconds, journal, out, start_time):
    owns_marker=False
    while handle.poll() is None:
        elapsed=time.monotonic()-start_time
        if elapsed>=seconds and not marker.exists():
            with marker.open("x",encoding="utf-8") as stream:
                json.dump({"launcher_pid":stage["pid"],"requested_at":utc(),
                           "reason":"whole-process BASE administrative boundary"},stream)
                stream.write(chr(10))
            owns_marker=True
            annotate(journal,out,{"event":"base_pause_requested","launcher_pid":stage["pid"],
                                  "elapsed_wall_seconds":elapsed,"stop_marker":str(marker)})
        time.sleep(2)
    rc=handle.wait()
    if owns_marker:
        if read(marker)["launcher_pid"]!=stage["pid"]:
            raise ValueError("BASE stop marker changed ownership before checkpointed exit.")
        shutil.copyfile(marker,out/f"base-stop-{stage['pid']}.json")
        marker.unlink()
    return rc,time.monotonic()-start_time


def base_writer(study):
    profile=study/"trial-process-cost.jsonl"
    rows=[json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines() if line]
    return rows[-1]["runtime"]["pid"]


def preserve_base(study,out,pid):
    dest=out/f"base-after-{pid}"
    dest.mkdir()
    for name in ("study-identity.json","trial-process-cost.jsonl","trial/summary.json"):
        f=study/name
        if f.is_file():
            shutil.copyfile(f,dest/name.replace("/","--"))
    for path in (study/"trial").glob("trial__*"):
        pause=path/"administrative-pauses.jsonl"
        checkpoint=path/"student.latest.pt"
        if pause.is_file() and checkpoint.is_file() and not (path/"receipt.json").exists():
            partial=dest/path.name
            partial.mkdir()
            for name in ("administrative-pauses.jsonl","progress.jsonl","student.latest.pt","setup.json"):
                if (path/name).is_file():
                    shutil.copyfile(path/name,partial/name)
    return {f.relative_to(dest).as_posix():digest(f) for f in dest.rglob("*") if f.is_file()}


def check_base(source,approved):
    if git(source,"rev-parse","HEAD")!=approved["base_git_commit"] or git(source,"status","--porcelain"):
        raise ValueError("BASE must continue from the already frozen clean source.")
    if digest(Path(approved["ledger"]))!=approved["ledger_sha256"]:
        raise ValueError("Approved input ledger changed.")


def run(args,out,journal):
    old,vision,base=wait_previous(args.prior_bridge)
    queue=Path(extract(vision["argv"],"--output"))
    study=Path(extract(base["argv"],"--output"))
    source=Path(base["cwd"])
    if not all(p.resolve().is_relative_to(ROOT/"artifacts") for p in (queue,study,source,out)):
        raise ValueError("Custody scope is confined to the existing assigned worker artifacts.")
    check_base(source,old)
    registry=read(queue/"queue_status.json")
    rep_inputs(registry)
    charged=old["rep_prior_wall_seconds"]
    _,state=progress(study)
    actual_base=base_writer(study)
    if running(actual_base):
        raise ValueError("The existing BASE CUDA writer is still alive.")
    preceding=preserve_base(study,out,actual_base)
    annotate(journal,out,{"event":"observe_active_rep","pid":vision["pid"],"prior_rep_charged_wall_seconds":charged,
                          "base_terminal_slots":state["recorded"],"last_base_launcher_pid":base["pid"],"last_base_writer_pid":actual_base,
                          "prior_base_exit_code":base["exit_code"],"base_snapshot_sha256":preceding,
                          "rep_lock":str(queue/".queue.lock"),"base_lock":str(study/".segment.lock"),
                          "original_base_identity_sha256":digest(study/"study-identity.json")})
    clock=None
    if args.continued_clock is not None:
        ref=read(args.continued_clock)
        prior=next(e for e in ref["events"] if e["event"]=="rep_productive_clock")
        if prior["pid"]!=vision["pid"]:
            raise ValueError("The inherited observer clock belongs to a different REP launch.")
        clock=datetime.fromisoformat(prior["at"])
    rep=wait_vision(vision,queue,state["recorded"]<24,args.vision_minutes,journal,out,prior_clock=clock)
    charged+=rep["wall_seconds"]
    base_turn=2
    vision_turn=2
    while True:
        summary,state=progress(study)
        n=state["recorded"]
        if n<24 and "base_failure" not in journal:
            check_base(source,old)
            pause=Path(extract(base["argv"],"--stop-file"))
            if pause.is_file():
                raise ValueError("Unexpected external BASE pause marker.")
            before=digest(summary)
            argv=revise(base["argv"],{"--max-new-jobs":24-n,"--wall-minutes":args.language_minutes})
            begin=time.monotonic()
            handle,stage=start(f"base-c01-turn-{base_turn:02d}",argv,source,out,journal)
            rc,whole=wait_base(handle,stage,pause,args.language_minutes*60,journal,out,begin)
            after_path,after=progress(study)
            actual=base_writer(study)
            if running(actual):
                raise ValueError("The previous BASE training PID has not exited.")
            hashed=preserve_base(study,out,stage["pid"])
            annotate(journal,out,{"event":"base_exit","pid":actual,"launcher_pid":stage["pid"],"exit_code":rc,
                                  "wall_seconds":whole,
                                  "input_summary_sha256":before,"terminal_slots_before":n,"terminal_slots_after":after["recorded"],
                                  "final_summary_sha256":digest(after_path),"base_snapshot_sha256":hashed})
            base_turn+=1
            n=after["recorded"]
            if rc:
                journal["base_failure"]=rc
                annotate(journal,out,{"event":"fallback_to_rep","reason":"BASE segment failed"})
        allowance=(480*60-charged)/60
        if rep["status"]=="succeeded" or allowance<=0:
            if n==24 or "base_failure" in journal:
                break
            continue
        rep_inputs(rep)
        pause=queue/"pause.request"
        if pause.exists():
            receipt=read(pause)
            if receipt["supervisor_pid"]!=rep["pid"]:
                raise ValueError("Refusing to remove an unrelated REP stop marker.")
            pause.unlink()
        argv=revise(vision["argv"],{"--wall-minutes":allowance})
        handle,stage=start(f"rep-continue-turn-{vision_turn:02d}",argv,ROOT,out,journal)
        rep=wait_vision(stage,queue,n<24 and "base_failure" not in journal,args.vision_minutes,journal,out,handle)
        charged+=rep["wall_seconds"]
        vision_turn+=1
        if (n==24 or "base_failure" in journal) and (rep["status"]=="succeeded" or charged>=480*60):
            break
    annotate(journal,out,{"event":"custody_complete","original_rep_charged_wall_seconds_total":charged,
                          "base_first24_terminal":n,"rep_status":rep["status"]})
    return journal.get("base_failure",0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-bridge",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--continued-clock",type=Path)
    parser.add_argument("--vision-minutes",type=float,default=90)
    parser.add_argument("--language-minutes",type=float,default=90)
    args=parser.parse_args()
    if not 0<args.vision_minutes<=90 or not 0<args.language_minutes<=90:
        parser.error("Each administrative quantum is bounded by 90 minutes.")
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/"artifacts"):
        parser.error("Write the custody journal inside the assigned artifacts directory.")
    out.mkdir(parents=True,exist_ok=False)
    lock=ROOT/"artifacts"/".rep-base-gpu-custody.lock"
    journal={"supervisor_pid":os.getpid(),"lock":str(lock),"events":[],
             "old_bridge":str(args.prior_bridge.resolve()),"source":git(ROOT,"rev-parse","HEAD")}
    with lease(lock):
        annotate(journal,out,{"event":"observer_armed","argv":[sys.executable,"-B","-X","utf8",*sys.argv]})
        print(f"gpu_custody_pid={os.getpid()} journal={out / 'custody.json'}",flush=True)
        try:
            return run(args,out,journal)
        except Exception as error:
            annotate(journal,out,{"event":"custody_error","error":f"{type(error).__name__}: {error}"})
            raise


if __name__=="__main__":
    raise SystemExit(main())
