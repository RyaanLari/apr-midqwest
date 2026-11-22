"""Bind the native CPU8 field result, compact replay and signed custody."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from audit_return import verify

REF="7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4"
RELEASE="5356c425c1ef9204164b18c404db028e559aa997"
PREFIX="handoff/language-minilm-v1/peer/w2-pred-geom-pre/"


def audit(repo):
    def data(rev,p):
        return subprocess.check_output(["git","-C",str(repo),"show",f"{rev}:{p}"])
    def peer(f):
        return data(REF,PREFIX+f)
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    r=json.loads(peer("result.json"))
    verify(repo,r)
    execution=json.loads(peer("EXECUTION.json"))
    outer=json.loads(peer("outer.json"))
    scalar=json.loads(peer("SINGLE-SCALAR.json"))
    launch=data(RELEASE,"handoff/language-minilm-v1/pred-geom-pre/LAUNCH.json")
    assert execution["release"]==RELEASE and sha(launch)==execution["launch_sha256"]
    assert execution["outer"]==outer and sha(peer("outer.json"))==execution["outer_sha256"]
    assert outer["active_at_exit"]==outer["exit_code"]==0 and outer["termination_reason"] is None
    assert outer["wall_max_s"]==120 and outer["affinity_cpu"]==8 and outer["outer_wall_s"]<120
    assert outer["peak_job_committed_bytes"]<outer["hard_job_commit_limit_bytes"]<2684354560
    assert all(rec["affinity"]==[8] for rec in outer["observed_processes"].values())
    assert execution["gpu_idle_before"]["utilization_percent"]==execution["gpu_check_after_job"]["utilization_percent"]=="0"
    assert r["resource"]["pid"]==17840 and str(r["resource"]["pid"]) in outer["observed_processes"]
    for v in execution["source_files"].values():
        commit,path=v["source"].split(":",1)
        b=data(commit,path)
        assert sha(b)==v["sha256"] and len(b)==v["bytes"]
    inventory=execution["local_file_inventory"]
    checked={}
    for k,v in inventory.items():
        if k.endswith(".json"):
            b=peer(k)
            assert sha(b)==v["sha256"] and len(b)==v["bytes"]
            checked[k]=v
    for row in r["distance_rows"]:
        assert json.loads(peer(f"batch-{row['batch_index']:03d}.json"))==row
    assert scalar["logits_archive_sha256"]==r["logits_archive_sha256"]==inventory["logits-fp32.npz"]["sha256"]
    assert scalar["result_sha256"]==checked["result.json"]["sha256"]
    assert scalar["batch_logits_sha256"]==r["distance_rows"][0]["teacher_logits_sha256"]
    assert scalar["batch"]==10 and scalar["predictor_key"]==r["distance_rows"][0]["identity"]["keys"][0]
    assert scalar["vocabulary_index"]==scalar["predictor_row_index"]==scalar["head_calls"]==0 and scalar["product_count"]==768
    assert struct.pack("<f",scalar["saved_fp32_logit"]).hex()==scalar["saved_fp32_bytes_hex"]
    assert math.isclose(abs(scalar["saved_fp32_logit"]-scalar["scalar_fp64_product_fsum"]),scalar["absolute_error"])
    assert scalar["cpu_affinity"]==[8]
    return dict(native_return=REF,field_release=RELEASE,reconciled_by="01a20188-578d-7c50-9e0a-8b861cdf3f46",
                checked_compact_files=checked,peer_only_raw_logit_inventory=inventory["logits-fp32.npz"],
                execution_sha256=sha(peer("EXECUTION.json")),scalar_sha256=sha(peer("SINGLE-SCALAR.json")),
                empirical=r["rank_statistics"],js_nats_min=min(min(b["js_nats"]) for b in r["distance_rows"]),
                js_nats_max=max(max(b["js_nats"]) for b in r["distance_rows"]),
                timings=outer["outer_wall_s"],cpu_peak_commit_bytes=outer["peak_job_committed_bytes"],
                child_running_s=r["time_s"]["total"],logit_projection_total_s=sum(r["time_s"]["head_fp32_for_each_window"]),
                checked_scalar_abs=scalar["absolute_error"],checked_probability_js_abs=r["distance_rows"][0]["parity"]["max_abs_probability_js"],
                local_teacher_logits_or_weights_opened=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--output",type=Path)
    ns=p.parse_args()
    out=json.dumps(audit(ns.repo),indent=2,allow_nan=False)+"\n"
    if ns.output:
        with ns.output.open("x",encoding="utf-8",newline="\n") as f:
            f.write(out)
    else:
        print(out,end="")
