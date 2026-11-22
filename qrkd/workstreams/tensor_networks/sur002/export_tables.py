"""Compact CSV lookup tables for the full SUR-002 frontiers and pre/post checkpoint evidence."""
import argparse
import csv
import json
from pathlib import Path


def read(p):return json.loads(p.read_bytes())


def write(p,rows):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    folder=args.out
    z=read(folder/"summary.json")
    sensitivity=read(folder/"quality_sensitivity_results.json")
    records=[]
    for name,views in z["quality"].items():
        cond,arm=name.split("/")
        c=z["costs"][name]
        for view,v in views.items():
            a=v["accuracy"]
            d=a["versus_struct"]
            ce=v["mean_ce"]["versus_struct"]
            s=sensitivity["cells"][name+"/"+view]["accuracy"]["versus_struct"]
            t=z["terminal_diagnostics"].get(name+"/"+view,{})
            records.append({"condition":cond,"arm":arm,"view":view,"primary_matched_view":view==("clean" if cond=="native_clean" else "shifted"),
                "seeds":d["n"],"quality_images":1536,"accuracy":a["absolute"]["mean"],"accuracy_minus_struct":d["mean"],
                "acc_ci95_low":d["interval"][0],"acc_ci95_high":d["interval"][1],"tost_lower":d["tost_90"][0],
                "tost_upper":d["tost_90"][1],"acc_equivalence_local":d["tost_local"],"acc_equivalence_six":d["tost_six_contrast_outcome"],
                "ce_minus_struct":ce["mean"],"ce_equivalence_local":ce["tost_local"],"ce_equivalence_six":ce["tost_six_contrast_outcome"],
                "sensitivity_images":1531,"sensitivity_accuracy_minus_struct":s["mean"],"sensitivity_tost_local":s["tost_local"],
                "sensitivity_tost_six":s["tost_six_contrast_outcome"],"cost_reference":c["reference"],
                "mean_trajectory_s":c["marginal"]["mean"],"mean_first_update_relative":z["weights"][name]["actual_first_update"]["mean"],
                "mean_student_own_terminal_rmse":t.get("student_value_rmse",{}).get("mean"),
                "mean_student_own_terminal_jacobian_relative":t.get("student_relative_gradient",{}).get("mean"),
                "own_terminal_all_thresholds_pass":int(round(t["all_upstream_diagnostic_cutoffs"]["mean"]*d["n"])) if t else None,
                "fit_only_break_even":c["fit_only"]["break_even_whole_independent_runs"],
                "search_inclusive_break_even":c["search_inclusive"]["break_even_whole_independent_runs"],
                "bank_inclusive_break_even":c["bank_plus_search"]["break_even_whole_independent_runs"],
                "whole_survey_break_even":c["complete_upstream_survey_sensitivity"]["break_even_whole_independent_runs"]})
    write(folder/"quality_cost.csv",records)
    probes=read(folder/"probe_summary.json")
    cols=[]
    for key,metrics in probes.items():
        cond,trajectory,step,phase,view,method=key.split("/")
        cols.append({"condition":cond,"trajectory":trajectory,"step":int(step),"phase":phase,"view":view,"map":method,
                     "matched_view":view==("shifted" if cond!="native_clean" and int(step)>64 else "clean"),
                     "joint_value_and_raw_gradient_passes":sum(metrics["passes_both_roles"]["values"]),
                     "seeds":len(metrics["passes_both_roles"]["values"]),
                     **{k+"_mean":metrics[k]["mean"] for k in ("student_rmse","student_grad_relative","student_grad_cosine","teacher_rmse","teacher_grad_relative","teacher_grad_cosine","huber_relative")}})
    write(folder/"drift.csv",cols)
