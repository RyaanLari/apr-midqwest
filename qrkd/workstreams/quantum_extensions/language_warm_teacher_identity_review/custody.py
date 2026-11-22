"""Verify original CPU0 process, frozen source and retained scientific-output byte custody."""
import hashlib
import json
from check import raw

R="043822603230d0141cc9ed166b3e53ca74cac868"
D="handoff/language-minilm-v1/peer/w2-warm-teacher-id/"


def sha(b):return hashlib.sha256(b).hexdigest()


def packing(b,expected):
    if sha(b)==expected:return "as archived"
    lf=b.replace(b"\r\n",b"\n")
    if sha(lf)==expected:return "LF"
    if sha(lf.replace(b"\n",b"\r\n"))==expected:return "CRLF"
    raise ValueError("No matching digest")


def main():
    def fetch(n):return raw(R,D+n)
    x=json.loads(fetch("native/EXECUTION.json"))
    ob=fetch("native/outer.json");outer=json.loads(ob)
    assert outer==x["outer"]
    po=packing(ob,x["outer_sha256"])
    files={}
    for name,idx in x["files"].items():
        b=fetch("native/"+name)
        assert sha(b)==idx["sha256"] and len(b)==idx["bytes"]
        files[name]=sha(b)
    source={}
    for k,idx in x["source"].items():
        ref,n=idx["source"].split(":",1)
        src=raw(ref,n)
        fmt=packing(src,idx["sha256"])
        source[k]=dict(hash=idx["sha256"],packing=fmt)
    term=json.loads(fetch("NATIVE-RETURN.json"))
    assert x["gpu_compute_pids_before"]==[] and x["thread_count"]==1 and x["cpu"]==0
    assert x["checkpoint_sha256_after"]==x["checkpoint_sha256_before"]=="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
    assert outer["outer_wall_s"]==term["measured_outer_s"]<150 and outer["peak_job_committed_bytes"]==term["peak_job_commit_bytes"]<5905580032
    assert outer["exit_code"]==outer["active_at_exit"]==0 and outer["termination_reason"] is None
    assert term["updates"]==term["development_scores"]==0 and not term["cuda_initialized"]
    return dict(field_commit=R,source=source,files=files,external_s=outer["outer_wall_s"],
                peak_job_committed_bytes=outer["peak_job_committed_bytes"],original_restored=True,
                measured_after_gpu=True,outer_sha256=x["outer_sha256"],outer_packing=po,exit_code=0,
                execution_sha256=sha(fetch("native/EXECUTION.json")),actor=x["native_owner"])


if __name__=="__main__":print(json.dumps(main(),sort_keys=True,indent=2))
