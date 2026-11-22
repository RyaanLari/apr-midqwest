"""Authenticate the original CPU trace and recalculate observed pass dispersion and dtype roundtrip."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
PREFIX="workstreams/quantum_extensions/language_teacher_cache/"
PIN="d03b53f41e379ddaba4e7d7b8bf7d918f198edbe"


def main(worker,out):
    original=worker/PREFIX; access=json.loads((original/"ACCESSION.json").read_bytes())
    def get(p):return json.loads(p.read_bytes())
    def gitfile(rel):return subprocess.check_output(["git","show",PIN+":"+PREFIX+rel],cwd=ROOT)
    for file,desc in access["files"].items():
        raw=(original/file).read_bytes()
        if len(raw)!=desc["bytes"] or hashlib.sha256(raw).hexdigest()!=desc["sha256"]:
            raise ValueError("Original accession payload changed: "+file)
        if file.endswith(".hidden"):
            assert raw==gitfile(file)
        else:
            assert raw.replace(b"\r\n",b"\n")==gitfile(file)
    records=get(original/"run-01/result.json")
    published=get(original/"summary.json")
    cold=records["binding_s"]+sum(x["request_s"]+x["teacher_forward_s"]+x["put_fsync_s"] for x in records["captures"])
    assert math.isclose(cold,published["cold_cache_exclusive_s"],abs_tol=1e-10)
    bands={}
    for arm,r in records["trajectories"].items():
        t={mode:[sum(x["full_update_s"] for x in batch[i:i+2]) for i in (0,2)] for mode,batch in r.items()}
        benefits=[a-b for a,b in zip(t["online"],t["cached"])]
        mean=statistics.mean(benefits)
        bands[arm]={"observed_pass_times":t,"paired_saved_s":benefits,"paired_saved_sample_sd_s":statistics.stdev(benefits),
            "ratio_of_observed_means":statistics.mean(t["online"])/statistics.mean(t["cached"]),
            "break_even_from_mean":math.ceil(cold/mean) if mean>0 else None,
            "break_even_by_single_pass":[math.ceil(cold/v) if v>0 else None for v in benefits],
            "cold_inclusive_10_reuses_s":10*statistics.mean(t["cached"])+cold,"live_10_reuses_s":10*statistics.mean(t["online"])}
    losses=[]
    for path in sorted((original/"run-01").glob("*.hidden")):
        head,body=path.read_bytes().split(b"\n",1);meta=json.loads(head)
        a=np.frombuffer(body,dtype="<f4")
        half=a.astype(np.float16).astype(np.float32);diff=abs(half-a)
        losses.append({"key":meta["key"],"elements":len(a),"changed":int((half!=a).sum()),
           "max_abs":float(diff.max()),"rms":float(np.sqrt(np.mean(diff.astype(np.float64)**2)))})
    result={"producer":PIN,"accession_payloads":len(access["files"]),"accession_sha256":hashlib.sha256(gitfile("ACCESSION.json")).hexdigest(),
        "cold_exclusive_s":cold,"paired_timing":bands,"cpu_fp32_to_fp16_roundtrip":losses,
        "precision_scope":"Quantizing the retained CPU FP32 tensor is a different operation from capturing native FP16 CUDA execution."}
    out.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result["paired_timing"]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();main(a.worker,a.output)
