"""Check original CPU8 file custody against the process and per-anchor receipts."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
REF="be3c3b34bfd90121c2398ecb48a1357043f10746"
BASE="handoff/language-minilm-v1/peer/w2-l2-r1-pre/"


def raw(refpath):
    return subprocess.check_output(["git","show",refpath],cwd=ROOT)


def digest(data): return hashlib.sha256(data).hexdigest()


def packed(data,expected):
    for key,b in (("as-stored",data),("LF",data.replace(b"\r\n",b"\n")),
                  ("CRLF",data.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n"))):
        if digest(b)==expected:
            return key,b
    raise ValueError("Source digest disagrees under reversible newline packings.")


def check():
    ref=REF+":"+BASE
    exe=json.loads(raw(ref+"EXECUTION.json"))
    process,outer=packed(raw(ref+"outer.json"),exe["outer_sha256"])
    assert json.loads(outer)==exe["process"]
    proc=exe["process"]
    assert proc["exit_code"]==0 and proc["termination_reason"] is None and proc["active_at_exit"]==0
    assert proc["affinity_cpu"]==8 and set(proc["numerical_thread_environment"].values())=={"1"}
    assert proc["outer_wall_s"]<900 and proc["peak_job_committed_bytes"]<5.5*1024**3
    assert exe["native_owner"]=="01a202ee-f9e2-7663-9053-63a3b187b9df" and exe["output_was_absent"]
    files={}; observed={}
    for f,idx in exe["files"].items():
        pack,v=packed(raw(ref+"native/"+f),idx["sha256"])
        assert len(v)==idx["bytes"]
        observed[f]=json.loads(v)
        files[f]={**idx,"packing":pack}
    source={}
    for src,idx in exe["source_files"].items():
        pack,v=packed(raw(idx["source"]),idx["sha256"])
        assert len(v)==idx["bytes"]
        source[src]={**idx,"packing":pack}
    full=observed["calibration.json"]
    assert full["decision"]==exe["decision"]
    for i,a in enumerate(full["anchors"]):
        assert a==observed[f"anchor-{i:02d}.json"]
    assert observed["inputs.json"]["cpu_affinity"]==[8] and len(files)==6 and len(source)==4
    return dict(commit=REF,originals=files,sources=source,outer_sha256=exe["outer_sha256"],
                outer_packing=process,observer_sha256=digest(raw(ref+"EXECUTION.json")),observer=exe["native_owner"],
                wall=proc["outer_wall_s"],actor_seconds=full["wall_seconds"],peak_job_commit_bytes=proc["peak_job_committed_bytes"],
                matches_all_four_individual_anchors=True,logical_cpu=8,exit_code=0)


if __name__=="__main__": print(json.dumps(check(),indent=2,sort_keys=True))
