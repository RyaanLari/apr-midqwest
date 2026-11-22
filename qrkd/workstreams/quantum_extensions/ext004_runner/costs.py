"""Account measured shared teacher, per-arm cache, gradient, update, checkpoint and scoring work."""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics
import time

from core import (D,file_sha,read,require,save,setup,torch)
from engine import job_id,load_checkpoint


def ledger(root):
    sealed=read(root/"all-models.json")
    ev=read(root/"prediction-costs.json") if (root/"prediction-costs.json").is_file() else {}
    methods=defaultdict(list)
    max_loss_error=0.
    for row in sealed["checkpoints"]:
        job=row["job"]
        arm,seed=job["arm"],job["seed"]
        folder=root/"jobs"/job_id(seed,arm)
        endpoint=read(folder/"endpoint.json")
        require(file_sha(folder/"checkpoint.pt")==row["checkpoint"] and file_sha(folder/"endpoint.json")==row["receipt_sha256"],
                "Changed endpoint inventory")
        cp=load_checkpoint(folder/"checkpoint.pt")
        trace=cp["trace"]
        coeff=0. if arm=="KD" else D.CFG["arms"][arm].get("coefficient",D.CFG["relation_coefficient"])
        for step in trace:
            expected=D.CFG["ce_coefficient"]*step["ce"]+D.CFG["kd_coefficient"]*step["kd"]+coeff*step["relation"]
            error=abs(expected-step["objective"])
            require(error<2e-6*max(1,abs(expected)),"Objective coefficients mismatch")
            max_loss_error=max(max_loss_error,error)
        q=trace[0]["gradient_sentinel"]
        if arm!="KD":
            require(q is not None and not q["teacher_target_requires_grad"],"Missing detached/live gradient audit")
        methods[arm].append({"seed":seed,"updates":len(trace),"pair_occurrences":sum(len_step["pairs"] for len_step in trace),
                             "student_gradient_sentinel":q,"first_full_gradient_norm":trace[0]["full_gradient_norm"],
                             "trace_update_seconds":endpoint["trace_fit_seconds"],"checkpoint_bytes":row["checkpoint_bytes"],
                             "peak_working_set_bytes":row["rss_peak_bytes"],
                             "cache_access_s":sum(seg["target_lookup"]["lookup_or_build_s"] for seg in row["segments"]),
                             "cold_target_builds":sum(seg["target_lookup"]["cold"] for seg in row["segments"]),
                             "prediction_s":ev.get(arm,{}).get(str(seed))})
    invocations=[read(p) for p in sorted((root/"attempts").glob("*.json"))] if (root/"attempts").exists() else []
    actual=defaultdict(float)
    for a in invocations:
        for j in a["jobs"]: actual[j["id"]]+=j["end_to_end_s"]
    comparisons=[]
    for contrast in D.CFG["contrasts"]:
        candidate=contrast["candidate"]
        if candidate not in methods: continue
        for reference in contrast["comparators"]:
            if reference not in methods: continue
            matches={row["seed"]:row for row in methods[reference]}
            paired=[]
            for a in methods[candidate]:
                seed=a["seed"]
                require(seed in matches,"Unpaired cost comparison")
                b=matches[seed]
                cj,rj=job_id(seed,candidate),job_id(seed,reference)
                paired.append({"seed":seed,"update_ratio":a["trace_update_seconds"]/b["trace_update_seconds"],
                               "with_observed_cache_access_ratio":(a["trace_update_seconds"]+a["cache_access_s"])/(b["trace_update_seconds"]+b["cache_access_s"]),
                               "end_to_end_job_ratio":actual[cj]/actual[rj] if cj in actual and rj in actual else None})
            comparisons.append({"contrast":contrast["id"],"candidate":candidate,"reference":reference,"paired":paired})
    return {"sealed_panel_sha256":file_sha(root/"all-models.json"),"method_costs":dict(methods),"paired_costs":comparisons,
            "max_objective_roundoff":max_loss_error,"actual_end_to_end_job_s":dict(actual),
            "invocation_total_s":sum(v["total_s"] for v in invocations),
            "failed_invocations":sum(v["status"]=="failed" for v in invocations),
            "shared_input_and_teacher_s":sum(v["shared_input_teacher_s"] for v in invocations),
            "discovery_score_source":"retained prediction wall per model includes model forward and argmax",
            "cost_scope":"Trace update wall excludes precompute, checkpoint I/O and evaluation. Actual job wall includes resume/setup/I/O. Invocation wall also includes failed attempts and final sealing."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    setup()
    save(args.out,ledger(args.root))
