"""Aggregate the frozen SHOT-002 paired development trajectories."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as stat
import sys

from scipy.stats import t


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def interval(values, family=1):
    mean=stat.fmean(values)
    sd=stat.stdev(values)
    radius=float(t.ppf(1-.05/(2*family),len(values)-1))*sd/math.sqrt(len(values))
    return {"mean":mean,"sd":sd,"lower":mean-radius,"upper":mean+radius,
            "family":family,"n_pairs":len(values),"individual":values}


def utility(arm,domain):
    d=arm["development"]
    if domain=="mnist":
        if d["examples"]!=2048 or d["accuracy"]!=d["correct"]/d["examples"]:
            raise ValueError("MNIST final evaluation mismatch.")
        return d["accuracy"]
    if d["tokens"]!=552 or d["nll"]!=d["nll_sum"]/d["tokens"]:
        raise ValueError("WikiText token aggregation mismatch.")
    return -d["nll"]


def paired(rows,term,ref,seeds,domain,margin,m=1):
    values=[]
    for seed in seeds:
        candidate,base=rows[term,seed],rows[ref,seed]
        if candidate["initial"]!=base["initial"] or candidate["tape"]!=base["tape"]:
            raise ValueError("Resumed arm changed a pairing invariant.")
        if domain=="mnist" and candidate["development"]["development_ids_sha256"]!=base["development"]["development_ids_sha256"]:
            raise ValueError("MNIST paired evaluation identities differ.")
        values.append(utility(candidate,domain)-utility(base,domain))
    uncertainty=interval(values,m)
    lo,hi=uncertainty["lower"],uncertainty["upper"]
    if lo>margin:
        status="material_benefit"
    elif hi< -margin:
        status="material_harm"
    elif lo>= -margin and hi<=margin:
        status="inside_practical_margin"
    elif lo>= -margin:
        status="excludes_material_harm"
    else:
        status="unresolved"
    return {"arm":term,"reference":ref,"paired_interval":uncertainty,"status":status,
            "seeds_inside_margin":sum(abs(x)<=margin for x in values),
            "candidate_endpoints":[rows[term,s]["development"] for s in seeds],
            "reference_endpoints":[rows[ref,s]["development"] for s in seeds]}


def cost(records, seeds, name):
    selected=[records[name,s] for s in seeds]
    return {key:stat.fmean(r[key] for r in selected) for key in (
        "modeled_shots","gaussian_equivalent_shots","student_settings","teacher_settings",
        "step_wall_seconds","evaluation_seconds","target_hits","stale_hits","maximum_stale_angle_drift"
    )}


def shifts(records,seeds,name):
    return {key:stat.fmean(r["first_update"][key]["relative_l2"] for r in (records[name,s] for s in seeds))
            for key in ("native_feature","parameter","optimizer_update")}


def process(path,conf,domain):
    manifest=read(path/"manifest.json")
    if manifest["domain"]!=domain or manifest["status"]!="complete" or manifest["exit_code"]!=0:
        raise ValueError("Complete finished run required.")
    for name,expected in manifest["artifact_sha256"].items():
        if sha(path/name)!=expected:
            raise ValueError(f"Recorded artifact digest differs: {name}")
    data=manifest["trials"]
    doses=conf["q"][domain]
    seeds=conf["seeds"][domain]
    margin=conf["margin"][domain]
    primary={(r["arm"],r["seed"]):r for r in data if r["lane"]=="primary"}
    if len(primary)!=(2+2*len(doses))*len(seeds):
        raise ValueError("Fixed primary study incomplete.")
    out={"manifest_sha256":sha(path/"manifest.json"),"seeds":seeds,"margin":margin,"dose":conf["steps"][domain],
         "anchor":paired(primary,"exact","anchor",seeds,domain,margin),"sampled":[],
         "physical_shots":sum(r["physical_shots"] for r in data),
         "measured_wall_seconds":manifest["wall_seconds"],"measured_cpu_seconds":manifest["cpu_seconds"],
         "finite_training_updates":sum(r["completed_step"] for r in data)}
    for q in doses:
        phys=f"physical_{q}"
        gauss=f"gaussian_{q}"
        out["sampled"].append({
            "q":q,"physical_vs_exact":paired(primary,phys,"exact",seeds,domain,margin,len(doses)),
            "physical_vs_gaussian":paired(primary,phys,gauss,seeds,domain,margin),
            "gaussian_vs_exact":paired(primary,gauss,"exact",seeds,domain,margin),
            "physical_cost":cost(primary,seeds,phys),"gaussian_cost":cost(primary,seeds,gauss),
            "physical_first_update":shifts(primary,seeds,phys),"gaussian_first_update":shifts(primary,seeds,gauss),
        })
    if domain=="mnist":
        cache={(r["arm"],r["seed"]):r for r in data if r["lane"]=="cache"}
        cs=conf["cache"]["seeds"]
        out["cache"]={"seeds":cs,"q":conf["cache"]["q"],"costs":{},"comparisons":[]}
        for a in ("cold_cache_tape","target_cache","both_stale"):
            out["cache"]["costs"][a]=cost(cache,cs,a)
            out["cache"]["comparisons"].append(paired(cache,a,"exact",cs,domain,margin))
            if a!="cold_cache_tape":
                out["cache"]["comparisons"].append(paired(cache,a,"cold_cache_tape",cs,domain,margin))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--mnist",type=Path,required=True)
    p.add_argument("--wikitext",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    conf=read(a.config)
    result={d:process(getattr(a,d),conf,d) for d in ("mnist","wikitext")}
    with a.output.open("x",encoding="utf8") as f:
        json.dump({"task":"SHOT-002","config_sha256":sha(a.config),"argv":[sys.executable,"-B",*sys.argv],**result},
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
