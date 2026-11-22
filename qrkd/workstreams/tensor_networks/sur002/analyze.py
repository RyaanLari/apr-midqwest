"""Paired SUR-002 learning effects, checkpoint diagnostics and paid marginal/cold frontiers."""
import argparse
import collections
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import t
from cohorts import CFG,save,sha

HERE=Path(__file__).resolve().parent
SEEDS=CFG["seeds"]


def read(path):return json.loads(path.read_bytes())


def stats(values,alpha=.05):
    values=[float(x) for x in values if x is not None]
    n=len(values)
    if not n:
        return {"n":0,"values":[],"mean":None,"interval":None}
    m=statistics.mean(values)
    v=float(t.ppf(1-alpha/2,n-1))*statistics.stdev(values)/math.sqrt(n) if n>1 else None
    return {"n":n,"values":values,"mean":m,"interval":[m-v,m+v] if v is not None else None,
            "min":min(values),"max":max(values)}


def verdict(interval,margin):
    if interval is None:return "insufficient"
    lo,hi=interval
    if lo>-margin and hi<margin:return "equivalent"
    if lo>margin or hi< -margin:return "material_separation"
    return "unresolved"


def outcome(delta,margin):
    d=stats(delta)
    ci=stats(delta,.10)["interval"]
    conservative=stats(delta,.10/CFG["primary_contrasts"])["interval"]
    return {**d,"practical_margin":margin,"within_margin":sum(abs(x)<margin for x in delta),
            "tost_90":ci,"tost_local":verdict(ci,margin),"tost_bonferroni":conservative,
            "tost_six_contrast_outcome":verdict(conservative,margin)}


def quant(values):
    if not values:return None
    return dict(zip(("p05","median","p95"),map(float,np.quantile(values,[.05,.5,.95]))))


def paired_cost(own,exact,start):
    e=statistics.mean(exact)
    c=statistics.mean(own)
    diff=stats([a-b for a,b in zip(own,exact)])
    be=None if c>=e else max(1,math.ceil(start/(e-c)))
    return {"per_trajectory_seconds":c,"reference_per_trajectory_seconds":e,"setup":start,
            "paired_marginal_difference":diff,"candidate_faster_ci95":diff["interval"][1]<0,
            "break_even_whole_independent_runs":be,"reuse":{str(r):{"candidate":start+r*c,"exact":r*e,
                 "total_difference":start+r*(c-e)} for r in CFG["reuse_counts"]}}


def probe_summary(raws):
    group=collections.defaultdict(list)
    for (cond,seed,arm),rec in raws.items():
        for pr in rec["probes"]:
            for view,maps in pr["views"].items():
                for name,r in maps.items():
                    vals={"passes_both_roles":int(r["pass_value_and_raw_gradients"]),
                          "huber_relative":r["endpoint_huber_gradient"]["relative"],
                          "huber_cosine":r["endpoint_huber_gradient"]["cosine"]}
                    for role in ("student","teacher"):
                        a=r[role]
                        vals.update({role+"_rmse":a["value_rmse"],role+"_max":a["max_value"],
                            role+"_grad_relative":a["gradient"]["relative"],role+"_grad_cosine":a["gradient"]["cosine"],
                            role+"_signed_vjp_max":a["max_signed_endpoint_vjp_error"]})
                    group[cond,arm,pr["step"],pr["phase"],view,name].append((seed,vals))
    output={}
    for key,cells in group.items():
        cells.sort(key=lambda r:SEEDS.index(r[0]))
        assert len(cells)==len(SEEDS)
        output["/".join(map(str,key))]={k:stats([v[k] for _,v in cells]) for k in cells[0][1]}
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--canonical",type=Path,required=True)
    args=p.parse_args()
    raw=args.raw
    setup=read(raw/"setup.json")
    artifacts=args.canonical/"artifacts"
    search_manifest=artifacts/"SUR-001-D1-20261122/manifest.json"
    assert sha(search_manifest)==CFG["upstream_manifest"]
    search_record=read(search_manifest)
    legacy_bank=read(artifacts/"BANK-001-B1-MNIST-20261122/manifest.json")
    bank_source=artifacts/legacy_bank["source_trajectory_run"]/"manifest.json"
    source_cost={"bank_source_run":str(bank_source.parent.name),"bank_source_manifest_sha256":sha(bank_source),
           "bank_source_training_wall":read(bank_source)["wall_seconds"],"feature_capture_wall":setup["bank_capture_wall"],
           "entire_sur001_fit_wall":search_record["fit_wall_seconds"],
           "entire_sur001_evaluation_by_stage_wall":search_record["evaluation_cell_wall_seconds"],
           "common_downstream_teacher_training_wall":setup["teacher_training_wall"]}
    source_cost["entire_survey_fit_evaluation_bank_and_source_wall"]=sum(search_record["evaluation_cell_wall_seconds"].values())+search_record["fit_wall_seconds"]+source_cost["bank_source_training_wall"]+source_cost["feature_capture_wall"]
    seal=read(HERE/"training_seal.json")
    scored=read(raw/"quality.json")
    assert scored["seal"]==sha(HERE/"training_seal.json") and all(sha(raw/name)==h for name,h in seal["files"].items())
    rows={(r["condition"],r["seed"],r["arm"],r["view"]):r for r in scored["rows"]}
    assert len(rows)==2*seal["student_fits"] and all(r["count"]==1536 and len(r["predictions"])==1536 for r in rows.values())
    records={}
    for cond,arms in CFG["arms"].items():
        for seed in SEEDS:
            for arm in arms:
                r=read(raw/f"{cond}.{seed}.{arm}.json")
                records[cond,seed,arm]=r
    membership=read(HERE/"cohorts.json")
    train_ids=set(membership["train"])
    reserved=set(membership["quality"]) | set(membership["probes"])
    assert not train_ids & reserved
    refresh_checked=0
    for (condition,seed,arm),row in records.items():
        tape=read(raw/f"tape.{seed}.json")
        assert all(set(entry["ids"])<=train_ids for entry in tape)
        expected=CFG["refresh_after"] if arm in ("STRUCT","ONLINE16") else []
        assert [v["checkpoint"] for v in row["refresh"]]==expected
        for v in row["refresh"]:
            step=v["checkpoint"]
            history=tape[step-2:step]
            assert [h["step"] for h in history]==v["source_steps"]==[step-1,step]
            assert [i for h in history for i in h["ids"][:8]]==v["ids"]
            assert v["shifted_views"]==[condition!="native_clean" and h["step"]>=65 for h in history]
            assert not reserved & set(v["ids"]) and bool(v["training_cost"])==(arm=="ONLINE16")
            assert all(0<n<=16 for n in v["ranks"].values())
            assert v["oracle_gram_pair_values"]==512 and v["oracle_row_encodings"]==32
            refresh_checked+=1
    quality={}
    costs={}
    weights={}
    wall={}
    generation={}
    overall_steps=0
    total_refresh=0
    diag_wall=0.
    for cond,arms in CFG["arms"].items():
        for arm in arms:
            name=cond+"/"+arm
            rec=[records[cond,seed,arm] for seed in SEEDS]
            target=[records[cond,seed,"STRUCT"] for seed in SEEDS]
            assert all(x["init"]==y["init"] and x["tape"]==y["tape"] and x["teacher"]==y["teacher"] for x,y in zip(rec,target))
            quality[name]={}
            for view in ("clean","shifted"):
                own=[rows[cond,s,arm,view] for s in SEEDS]
                ref=[rows[cond,s,"STRUCT",view] for s in SEEDS]
                plain=[rows[cond,s,"KD",view] for s in SEEDS]
                dd={}
                for metric,margin in (("accuracy",CFG["quality_margin_accuracy"]),("mean_ce",CFG["quality_margin_ce"])):
                    vals=[r[metric] for r in own]
                    dd[metric]={"absolute":stats(vals),"versus_struct":outcome([v-r[metric] for v,r in zip(vals,ref)],margin),
                               "versus_kd":outcome([v-r[metric] for v,r in zip(vals,plain)],margin)}
                dd["prediction_disagreement_with_struct"]=stats([sum(a!=b for a,b in zip(o["predictions"],r["predictions"]))/o["count"]
                                                               for o,r in zip(own,ref)])
                quality[name][view]=dd
            weights[name]={"identical_final_states":sum(x["final_state"]==y["final_state"] for x,y in zip(rec,target)),
                "actual_first_update":stats([x["first_update"]["actual"]["relative"] for x in rec]),
                "first_total_gradient":stats([x["first_update"]["total_objective_gradient"]["relative"] for x in rec])}
            times=[x for r in rec for x in r["updates"]]
            overall_steps+=len(times)
            charged=[[v for v in r["refresh"] if v["training_cost"]] for r in rec]
            total_refresh+=sum(map(len,charged))
            aux=[pr["wall"] for r in rec for pr in r["probes"]]+[v["wall"] for r in rec for v in r["refresh"] if not v["training_cost"]]
            diag_wall+=sum(aux)
            ss=[r["initialization_wall"]+sum(x["wall"] for x in r["updates"])+sum(x["wall"] for x in f) for r,f in zip(rec,charged)]
            wall[cond,arm]=ss
            costs[name]={"marginal":stats(ss),"summed_step_cpu":sum(x["cpu"] for x in times),"summed_step_wall":sum(x["wall"] for x in times),
                "first_step_wall":quant([r["updates"][0]["wall"] for r in rec]),"warm_step_wall":quant([x["wall"] for x in times if x["step"]>1]),
                "relation_forward":quant([x["relation_forward"] for x in times]),"paid_refits":sum(map(len,charged)),
                "refit_seconds_per_trajectory":stats([sum(x["wall"] for x in f) for f in charged]),
                "refit_seconds_per_event":quant([x["wall"] for f in charged for x in f]),"peak_rss":max(r["peak_rss"] for r in rec),
                "separate_diagnostic_seconds":sum(aux)}
            counted=32*128*2 if arm in ("DIRECT","STRUCT") else 0
            live_width={"NY16":16,"ONLINE16":16,"NY8":8}.get(arm,0)
            generation[name]={"training_matching_pairs_per_trajectory":128*(0 if arm=="KD" else (8 if arm in ("TRIG","COS") else 32)),
                "matched_exact_pairs_both_roles_per_trajectory":counted,
                "live_landmark_cross_kernel_values_both_roles_per_trajectory":2*16*live_width*128,
                "refresh_gram_pair_values_all_trajectories":sum(x["oracle_gram_pair_values"] for f in charged for x in f),
                "refresh_current_row_oracles_all_trajectories":sum(x["oracle_row_encodings"] for f in charged for x in f)}
    ref_costs={}
    for cond,arms in CFG["arms"].items():
        candidates=[a for a in ("STRUCT","DIRECT") if a in arms]
        best=min(candidates,key=lambda a:statistics.mean(wall[cond,a]))
        ref_costs[cond]=best
        for arm in arms:
            pri={"ONLINE16":"NY16","NY16":"NY16","NY8":"NY8","MLPVG":"MLPVG"}.get(arm)
            fit=search=bank=0.
            if pri:
                cold=setup["frontiers"][pri]
                fit=cold["cold_candidate_fit_s"]+setup["map_load_wall"][pri]
                search=cold["cold_search_s"]+setup["map_load_wall"][pri]
                bank=search+setup["bank_capture_wall"]
            name=cond+"/"+arm
            costs[name]["reference"]=best
            costs[name]["fit_only"]=paired_cost(wall[cond,arm],wall[cond,best],fit)
            costs[name]["search_inclusive"]=paired_cost(wall[cond,arm],wall[cond,best],search)
            costs[name]["bank_plus_search"]=paired_cost(wall[cond,arm],wall[cond,best],bank)
            whole_survey=(source_cost["entire_survey_fit_evaluation_bank_and_source_wall"]+setup["map_load_wall"][pri]) if pri else 0.
            costs[name]["complete_upstream_survey_sensitivity"]=paired_cost(wall[cond,arm],wall[cond,best],whole_survey)
            if pri:
                upper=fit+setup["cost_sensitivity"][pri]["unallocated_role_upper_s"]
                costs[name]["standalone_fit_upper_sensitivity"]=paired_cost(wall[cond,arm],wall[cond,best],upper)
            shared_teacher=setup["teacher_training_wall"]
            costs[name]["from_fresh_common_teacher_at_one_run"]={
                "candidate_seconds":shared_teacher+bank+statistics.mean(wall[cond,arm]),
                "exact_seconds":shared_teacher+statistics.mean(wall[cond,best])}
    # Event-to-event accounting captures checkpoints, JSON, GC and all research probes with ±1s per endpoint.
    events=[json.loads(v) for v in (raw/"events.jsonl").read_text().splitlines()]
    processes=[read(p) for p in sorted(raw.glob("training-process-*.json"))]
    elapsed=(datetime.fromisoformat(events[-1]["utc"])-datetime.fromisoformat(processes[0]["utc"])).total_seconds()
    summary={"fits":len(records),"completed_optimizer_steps":overall_steps,"real_online_refits":total_refresh,"checked_refresh_receipts_including_diagnostics":refresh_checked,
        "quality_rows":sum(x["count"] for x in rows.values()),"seal_digest":sha(HERE/"training_seal.json"),
        "cold_source":setup,"upstream_cost_sources":source_cost,"quality":quality,"weights":weights,"costs":costs,"oracle_generation":generation,
        "reference_by_condition":ref_costs,"processes":processes,"research_run_elapsed_seconds_rounded":elapsed,
        "diagnostics_and_diagnostic_refits_wall":diag_wall,"final_quality_wall":sum(r["wall"] for r in rows.values())}
    terminal=read(raw/"terminal_diagnostics.json")
    deployed=collections.defaultdict(list)
    for row in terminal["measurements"]:
        condition,seed,arm,view=(row[k] for k in ("condition","seed","arm","view"))
        assert row["model"]==records[condition,seed,arm]["final_state"]
        d=row["diagnostic"]
        deployed[(condition,arm,view)].append((seed,{
            "both_roles_pass":int(d["pass_value_and_raw_gradients"]),
            "student_value_rmse":d["student"]["value_rmse"],"student_max_value":d["student"]["max_value"],
            "teacher_value_rmse":d["teacher"]["value_rmse"],"student_relative_gradient":d["student"]["gradient"]["relative"],
            "teacher_relative_gradient":d["teacher"]["gradient"]["relative"],"student_gradient_cosine":d["student"]["gradient"]["cosine"],
            "huber_relative_gradient":d["endpoint_huber_gradient"]["relative"],
            "shared_huber_relative":d["shared_row_huber_gradient"]["relative"],
            "shared_huber_cosine":d["shared_row_huber_gradient"]["cosine"],
            "all_upstream_diagnostic_cutoffs":int(d["pass_value_and_raw_gradients"] and
                d["shared_row_huber_gradient"]["relative"] is not None and d["shared_row_huber_gradient"]["relative"]<=.10 and
                d["shared_row_huber_gradient"]["cosine"] is not None and d["shared_row_huber_gradient"]["cosine"]>=.95)}))
    summary["terminal_diagnostics"]={}
    for key,entries in deployed.items():
        entries.sort(key=lambda z:SEEDS.index(z[0]))
        assert len(entries)==len(SEEDS)
        summary["terminal_diagnostics"]["/".join(key)]={n:stats([v[n] for _,v in entries]) for n in entries[0][1]}
    summary["terminal_diagnostic_verification_wall"]=terminal["wall"]
    save(args.out/"summary.json",summary)
    save(args.out/"probe_summary.json",probe_summary(records))
    inventory={p.relative_to(raw).as_posix():{"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(raw.rglob("*")) if p.is_file()}
    save(args.out/"raw_inventory.json",{"raw_name":raw.name,"files":inventory,"count":len(inventory),"bytes":sum(x["bytes"] for x in inventory.values())})
    print("verified",len(records),overall_steps,total_refresh,len(inventory))


if __name__=="__main__":
    main()
