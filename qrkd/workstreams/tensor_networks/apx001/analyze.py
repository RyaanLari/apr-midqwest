"""Aggregate dated APX-001 raw coordinates into per-cell summaries and paired checkpoint changes."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def export_table(path, rows):
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def quant(values,p):
    return float(np.quantile(values,p)) if len(values) else None


def analyze(raw,out):
    stages={phase:read(raw/(phase+".json")) for phase in ("development","late")}
    assert all(s["status"]=="passed" for s in stages.values())
    ds,ls=stages.values()
    assert ds["commit"]==ls["commit"]
    selection=read(raw/"selection.json")
    assert ds["selection_sha256"]==sha(raw/"selection.json")==ls["selection_sha256_before_access"]
    assert selection["frozen_at"]<ls["start"] and selection["input_summary_sha256"]==sha(raw/"development-summaries.json")
    assess=[]
    raw_cells={}
    costs={"exact_paired_forwards":0,"exact_paired_vjps":0,"preflight_pair_forwards":0,"vjp_pair_forwards":0,
           "vjp_pairs":0,"extra_guard_checks":0,"reverse_chunks":0,"unique_preflight_rows":0,"preflight_cut_events":0}
    totals={}
    underlying=[]
    for s in stages.values():
        assert len({e["name"] for e in s["cells"]})==len(s["cells"])
        for e in s["cells"]:
            p=raw/e["name"]
            assert sha(p)==e["sha256"]
            x=read(p)
            kind,cohort,role,step,mode=[x[k] for k in ("modality","cohort","role","step","mode")]
            base=costs
            ref=x["exact_cost"]
            base["exact_paired_forwards"]+=ref["exact_oracle_pairs"]
            base["exact_paired_vjps"]+=ref["exact_oracle_pair_vjps"]
            underlying.append({"phase":s["stage"],"kind":kind,"cohort":cohort,"role":role,"step":step,"mode":mode,
                               "route":"independent_dense","cap":None,**ref})
            for cap,v in x["caps"].items():
                key=(kind,cohort,role,step,mode,int(cap))
                raw_cells[key]=(x["endpoint_keys"],v["rows"])
                assert len(v["rows"])==len(x["endpoint_keys"])==64
                for k in list(base)[2:]:
                    base[k]+=v["cost"][k]
                underlying.append({"phase":s["stage"],"kind":kind,"cohort":cohort,"role":role,"step":step,"mode":mode,
                                   "route":v["cost"]["path"],"cap":int(cap),**v["cost"]})
        summary=raw/(s["stage"]+"-summaries.json")
        assert sha(summary)==s["summaries_sha256"]
        for obj in read(summary):
            a=obj["summary"]
            line={k:obj[k] for k in ("modality","cohort","role","step","mode","bond")}
            key=tuple(line[k] for k in ("modality","cohort","role","step","mode","bond"))
            pairs=raw_cells[key][1]
            for name in ["pairs","derivatives","undefined_cosine","one_stationary","both_stationary","small_exact_k"]:
                line[name]=a[name]
            normalized=[r["relative_grad"] for r in pairs if r["gradient_supported"]]
            assert abs(quant([r["abs_k"] for r in pairs],.95)-a["q"]["abs_k"]["p95"])<1e-14
            assert quant(normalized,.95)==(a["q"]["relative_grad"] or {}).get("p95")
            assert len(normalized)==a["derivatives"]
            for metric,qs in a["q"].items():
                if qs:
                    for q,v in qs.items():
                        line[metric+"_"+q]=v
            line["selection_cos_p05"]=a["selection_cos_p05"]
            for joint in a["joint"]:
                name=f'{joint["value_tolerance"]}_{joint["gradient_tolerance"]}'
                for field in ("both_pass","small_value_large_grad","unsupported_with_small_value"):
                    line[field+"_"+name]=joint[field]
            assess.append(line)
    assert len(raw_cells)==len(assess)
    drift=[]
    for key,(ends,rows) in raw_cells.items():
        domain,cohort,role,step,mode,bond=key
        if role!="student" or step==0:
            continue
        keys0,rows0=raw_cells[domain,cohort,role,0,mode,bond]
        assert ends==keys0
        def deltas(metric):
            return [b[metric]-a[metric] for a,b in zip(rows0,rows) if a.get(metric) is not None and b.get(metric) is not None]
        record={"modality":domain,"cohort":cohort,"end_step":step,"mode":mode,"bond":bond,"pairs":len(rows)}
        for metric in ("abs_k","grad_l2","relative_grad","cosine","loss_g_approxtarget"):
            d=deltas(metric)
            record.update({metric+"_matched":len(d),metric+"_median_change":quant(d,.5),
                           metric+"_p95_abs_change":quant(np.abs(d),.95),metric+"_positive_change":sum(v>0 for v in d)})
        drift.append(record)
    # Descriptive entanglement strata on the final late student; bands declared in the plot description.
    entropy=[]
    for key,(_,rows) in raw_cells.items():
        domain,cohort,role,step,mode,bond=key
        if cohort!="late" or role!="student" or step!={"mnist":8,"wikitext":4}[domain] or bond!=1:
            continue
        for label,lo,hi in [("below_0.1_bits",0.,.1),("0.1_to_0.75_bits",.1,.75),("at_least_0.75_bits",.75,10.)]:
            rr=[r for r in rows if lo<=max(0,max(r["entropy_endpoints_bits"]))<hi]
            gg=[r["relative_grad"] for r in rr if r["gradient_supported"]]
            entropy.append({"modality":domain,"mode":mode,"entropy_band":label,"pairs":len(rr),"VJPs":len(gg),
                            "value_error_p50":quant([r["abs_k"] for r in rr],.5),
                            "relative_grad_p50":quant(gg,.5),"relative_grad_p95":quant(gg,.95)})
    # All data below the criterion additionally require intact native-coordinate gradient availability.
    exact=[r for r in assess if r["bond"]=={"f1":1,"p1":2,"f2":2,"f3_stress":4}[r["mode"]]]
    bad=[{"key":list(key),"reasons":dict(sorted({
         str(e["unsupported"]):sum(e2["unsupported"]==e["unsupported"] for r2 in v[1] for e2 in r2["endpoint"])
         for r in v[1] for e in r["endpoint"] if e["unsupported"] is not None}.items()))}
         for key,v in raw_cells.items() if any(not r["gradient_supported"] for r in v[1])]
    summary={"code":ds["commit"],"selection_sha256":ds["selection_sha256"],"decision":selection["selected"],
              "cells_per_phase":{k:len(s["cells"]) for k,s in stages.items()},"detailed_estimator_cells":len(assess),
              "costs":costs,"max_exact_route_value_error":max(v["abs_k_p100"] for v in exact),
              "max_exact_route_grad_component_error":max(v["grad_linf_p100"] for v in exact),
              "rows_with_rejected_derivatives":sum(v["pairs"]-v["derivatives"] for v in assess),
              "unsupported_cells":bad,"real_pair_gradient_rows":sum(v["derivatives"] for v in assess),
              "stages":{k:{f:s[f] for f in ("start","end","wall_s","cpu_s","peak_working_set_bytes","pid")} for k,s in stages.items()},
              "late_final_student":[r for r in assess if r["cohort"]=="late" and r["role"]=="student" and
                        r["step"]=={"mnist":8,"wikitext":4}[r["modality"]] and r["bond"]==1],
              "small_value_large_gradient_total":sum(r["small_value_large_grad_0.01_0.1"] for r in assess),
              "exact_target_vs_approx_target_loss_examples":"per-pair delta=1 Huber native student-feature gradient difference L2; teacher derivative detached"}
    out.mkdir(exist_ok=True,parents=True)
    export_table(out/"atlas.csv",assess)
    export_table(out/"costs.csv",underlying)
    export_table(out/"paired_checkpoint_changes.csv",drift)
    export_table(out/"entropy_strata.csv",entropy)
    (out/"summary.json").write_bytes((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
    return raw_cells,summary


def plot(raw_cells,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(9,7),layout="constrained")
    methods={"f2":"Two-block fidelity","p1":"First-wire HS"}
    for j,(mode,title) in enumerate(methods.items()):
        for i,(domain,step) in enumerate([("mnist",8),("wikitext",4)]):
            ax=axs[i,j]
            _,all_rows=raw_cells[domain,"late","student",step,mode,1]
            rows=[r for r in all_rows if r["gradient_supported"]]
            x=[r["abs_k"] for r in rows]; y=[r["relative_grad"] for r in rows]
            c=[max(r["entropy_endpoints_bits"]) for r in rows]
            scatter=ax.scatter(x,y,c=c,cmap="viridis",s=23,alpha=.8,vmin=0,vmax=1)
            ax.set_xscale("symlog",linthresh=1e-7); ax.set_yscale("symlog",linthresh=1e-7)
            ax.axvline(.01,color="0.45",ls="--",lw=1); ax.axhline(.1,color="0.45",ls="--",lw=1)
            ax.grid(alpha=.14)
            ax.set_title(f"{domain.upper()} · {title} · {len(rows)}/{len(all_rows)} derivatives",fontsize=10)
            if i==1: ax.set_xlabel("Absolute kernel error")
            if j==0: ax.set_ylabel("Relative input-gradient L2 error")
    fig.colorbar(scatter,ax=axs.ravel().tolist(),label="Maximum exact central-cut entropy across the pair (bits)",shrink=.8)
    fig.suptitle("Rank-one approximation on the final late checkpoint")
    fig.savefig(out/"late_joint_errors.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    raw,out=map(Path,sys.argv[1:3])
    rows,s=analyze(raw,out)
    if "--plot" in sys.argv[3:]:
        plot(rows,out)
    print(s["detailed_estimator_cells"],s["costs"],s["rows_with_rejected_derivatives"])
