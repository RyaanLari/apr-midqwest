"""Assemble compact review measurements from complete domain receipts and the local reruns."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
from datetime import datetime,timezone


def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def write(p,obj):p.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())
def scan(a,law,q):
    return [r for r in a["rows"] if r["lane"]=="primary" and r["arm"]==f"{law}_{q}"]

def summarize(own,worker):
    out={"independent_replay_seed":104759,"physical_qpu_shots":0,"domains":{},"evidence":{}}
    cache=read(own/"actual-cache-block.json")
    for arm,steps in cache.items():
        d=worker/"shot002-t1-mnist"/f"cache--104759--{arm}"
        logged=[json.loads(l) for f in sorted(d.glob("updates-*.jsonl")) for l in f.read_bytes().splitlines()]
        for i,r in enumerate(steps):
            x=next(v for v in logged if v["step"]==i+1)
            for k,h in (("base","base_loss"),("relation","relation_loss"),("objective","loss"),
                        ("reuse","reuse"),("student_settings","student_settings"),("teacher_settings","teacher_settings")):
                if r[k]!=x[h]:
                    raise ValueError(("independent repeated batch",arm,i,k,r[k],x[h]))
    out["cache_replay"]={a:[{"reuse":r["reuse"],"angle_drift":r["angle_change"],"gradient_change":r["native_grad_change"],
                       "s":r["student_settings"],"t":r["teacher_settings"]} for r in v] for a,v in cache.items()}
    for domain in ("mnist","wikitext"):
        a=read(own/(domain+"-audit.json"))
        rawdir=worker/("shot002-t1-"+domain)
        manifest=read(rawdir/"manifest.json")
        identities=set()
        for cell in manifest["trials"]:
            key=f'{cell["lane"]}--{cell["seed"]}--{cell["arm"]}'
            if key in identities or read(rawdir/key/"receipt.json")!=cell:
                raise ValueError("Duplicate or stale summary for "+key)
            identities.add(key)
        qgrid=sorted({int(r["arm"].split("_")[1]) for r in a["rows"] if r["arm"].startswith("physical_")})
        moments=read(own/"real-start-resolution.json")
        costs=[]
        for q in qgrid:
            rows=scan(a,"physical",q);gauss=scan(a,"gaussian",q)
            costs.append({"q":q,"physical_shot_range":[min(r["shots"] for r in rows),max(r["shots"] for r in rows)],
              "mean_first_param_rel_error":statistics.mean(r["first"]["parameter"]["relative_l2"] for r in rows),
              "mean_first_native_rel_error":statistics.mean(r["first"]["native_feature"]["relative_l2"] for r in rows),
              "mean_actual_adam_step_rel_error":statistics.mean(r["first"]["optimizer_update"]["relative_l2"] for r in rows),
              "physical_first_start_l2_snr":next(r["empirical_l2_snr"] for r in moments if r["domain"]==domain and r["q"]==q and r["law"]=="physical"),
              "gaussian_first_start_l2_snr":next(r["empirical_l2_snr"] for r in moments if r["domain"]==domain and r["q"]==q and r["law"]=="gaussian")})
        caches={}
        for arm in ("cold_cache_tape","target_cache","both_stale"):
            rows=[r for r in a["rows"] if r["lane"]=="cache" and r["arm"]==arm]
            if rows:caches[arm]={"shots":[r["shots"] for r in rows],"student_settings":[r["student_settings"] for r in rows],
                "teacher_settings":[r["teacher_settings"] for r in rows],"angle_drift":[r["maximum_angle_drift"] for r in rows]}
        out["domains"][domain]={"runtime_commit":a["runtime_commit"],"fits":a["fits"],"updates":a["updates"],"files_hashed":a["files_hashed"],
             "manifest_sha256":a["producer_manifest_sha256"],"costs":costs,"cache_costs":caches,"contrasts":a["contrasts"]}
    out["analytic_witness"]=read(own/"witness.json")
    for name in ["real-start-resolution.json","witness.json","actual-cache-block.json","mnist-audit.json","wikitext-audit.json"]:
        out["evidence"][name]=sha(own/name)
    for domain,q in (("mnist",1024),("wikitext",16384)):
        for arm in ("exact",f"physical_{q}",f"gaussian_{q}"):
            n=f"{domain}-{arm}.json";out["evidence"][n]=sha(own/n)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--own",type=Path,required=True)
    p.add_argument("--worker",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    write(a.output,summarize(a.own,a.worker));print(sha(a.output))
