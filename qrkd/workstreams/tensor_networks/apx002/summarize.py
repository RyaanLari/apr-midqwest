"""Summarize registered paired seed cells and inventory immutable raw bytes."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import spearmanr,t

ROOT=Path(__file__).resolve().parents[3]
C=json.loads((ROOT/"configs/experiments/apx002_p1.json").read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n",encoding="utf8")


def interval(values):
    n=len(values)
    if not n:
        return {"n":0,"mean":None,"ci95":None}
    mean=statistics.mean(values)
    width=float(t.ppf(.975,n-1))*statistics.stdev(values)/math.sqrt(n) if n>1 else None
    return {"n":n,"mean":mean,"ci95":[mean-width,mean+width] if width is not None else None,
            "min":min(values),"max":max(values),"values":values}


def quant(values):
    return dict(zip(("p05","median","p95"),map(float,np.quantile(values,[.05,.5,.95])))) if values else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    rows={}
    for file in args.raw.glob("*.json"):
        fields=file.stem.split(".")
        if len(fields)==4 and fields[0] in {"vision","language"}:
            domain,seed,kernel,arm=fields
            rows[domain,int(seed),kernel,arm]=read(file)
    summary={"cells":{},"status":dict(collections.Counter(row["status"] for row in rows.values())),
             "total_arm_runs":len(rows),"total_actual_updates":sum(r["completed_steps"] for r in rows.values())}
    for domain in ("vision","language"):
        seeds=C[domain+"_seeds"]
        arms=C["full_arms"]+(C["short_arms"] if domain=="vision" else [])
        quality="accuracy" if domain=="vision" else "nll"
        thresholds=C["practical_dev_accuracy" if domain=="vision" else "practical_dev_nll"]
        for kernel in C["kernels"]:
            for arm in arms:
                records=[rows[domain,seed,kernel,arm] for seed in seeds]
                refs=[rows[domain,seed,kernel,"dense"] for seed in seeds]
                assert all(r["init"]==e["init"] and r["tape_hash"]==e["tape_hash"] for r,e in zip(records,refs))
                assert all(r["dev"]["0"][quality]==e["dev"]["0"][quality] for r,e in zip(records,refs))
                step=str(records[0]["intended_steps"])
                paired=[(r,e) for r,e in zip(records,refs) if step in r["dev"]]
                delta=[r["dev"][step][quality]-e["dev"][step][quality] for r,e in paired]
                rfinal=[r["dev"][step][quality] for r,e in paired]
                ce="cross_entropy_mean" if domain=="vision" else "ppl"
                first=[r["milestones"]["1"]["comparisons"] for r in records if "1" in r["milestones"]]
                first_keys={"student_pairs":"max_abs","teacher_pairs":"max_abs","native_relation_vjp":"relative",
                            "objective_gradient":"relative","adam_update":"relative"}
                first_result={name:interval([r[name][metric] for r in first if r[name][metric] is not None])
                              for name,metric in first_keys.items()}
                first_result["native_vjp_cosine"]=interval([r["native_relation_vjp"]["cosine"] for r in first
                                                           if r["native_relation_vjp"]["cosine"] is not None])
                times=[u for r in records for u in r["updates"]]
                per_seed_time=[sum(u["wall"] for u in r["updates"])/sum(u["wall"] for u in e["updates"][:int(step)])
                               for r,e in paired]
                result={"seeds":seeds,"intended_steps":int(step),"completed":sum(r["status"]=="complete" for r in records),
                        "initial_native_and_update":first_result,"final_quality":interval(rfinal),"quality_delta":interval(delta),
                        "secondary_quality_delta":interval([r["dev"][step][ce]-e["dev"][step][ce] for r,e in paired]),
                        "trajectory":{},"update_tolerances":{},"quality_tolerances":{},
                        "step_cost":{"all_first_seconds":quant([r["updates"][0]["wall"] for r in records if r["updates"]]),
                             "warm_seconds":quant([u["wall"] for u in times if u["step"]>1]),
                             "whole_cpu_seconds":sum(u["cpu"] for u in times),"whole_wall_seconds":sum(u["wall"] for u in times),
                             "paired_wall_ratio_vs_dense":interval(per_seed_time),"max_rss_bytes":max((u["rss_bytes"] for u in times),default=None)}}
                for cutoff in C["practical_update_relative"]:
                    v=first_result["adam_update"]["values"]
                    result["update_tolerances"][str(cutoff)]=[sum(abs(x)<=cutoff for x in v),len(v)]
                for cutoff in thresholds:
                    result["quality_tolerances"][str(cutoff)]=[sum(abs(x)<=cutoff for x in delta),len(delta)]
                for k in C[domain+"_milestones"]:
                    cell=[(r,e) for r,e in zip(records,refs) if str(k) in r["milestones"]]
                    if not cell:
                        continue
                    result["trajectory"][str(k)]={"weight_l2":interval([r["milestones"][str(k)]["comparisons"]["weights"]["l2_difference"] for r,e in cell]),
                        "relative_update":interval([r["milestones"][str(k)]["comparisons"]["adam_update"]["relative"] for r,e in cell])}
                    if str(k) in cell[0][0]["dev"]:
                        result["trajectory"][str(k)]["quality_delta"]=interval([r["dev"][str(k)][quality]-e["dev"][str(k)][quality] for r,e in cell])
                if len(delta)>=3 and len(set(abs(x) for x in delta))>1:
                    a=[r["milestones"]["1"]["comparisons"]["native_relation_vjp"]["relative"] for r,e in paired]
                    if None not in a and len(set(a))>1:
                        result["descriptive_rank_correlation_initial_vjp_vs_abs_quality"]=float(spearmanr(a,np.abs(delta)).statistic)
                summary["cells"][f"{domain}.{kernel}.{arm}"]=result
    summary["processes"]=[read(path) for path in sorted(args.raw.glob("*.process-*.json"))]
    write(out/"summary.json",summary)
    files={str(p.relative_to(args.raw)).replace("\\","/"):{"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size}
           for p in sorted(args.raw.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    write(out/"raw_inventory.json",{"raw_root":str(args.raw),"files":files,"count":len(files)})
    print(summary["status"],summary["total_actual_updates"],len(files))


if __name__=="__main__":
    main()
