"""Verify retained hashes, summarize matched measurements, and optionally render curves."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def quantiles(values):
    q=statistics.quantiles(values,n=4,method="inclusive")
    return {"minimum":min(values),"q25":q[0],"median":statistics.median(values),
            "q75":q[2],"maximum":max(values),"mad":statistics.median(abs(v-statistics.median(values)) for v in values)}


def summarize(raw):
    timing=json.loads((raw/"timing.json").read_bytes())
    acc=json.loads((raw/"accuracy.json").read_bytes())
    assert acc["gate"]=="passed" and timing["code"]==acc["code"]
    anchors={(i["n"],i["mode"]):i["hashes"] for i in acc["grid"]}
    rows,failures=[],[]
    for i,entry in enumerate(timing["cells"]):
        assert entry["index"]==i
        assert timing["plan"][i]==[entry["method"],entry["mode"],entry["n"]]
        blob=(raw/entry["file"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==entry["sha256"]
        cell=json.loads(blob)
        if cell["exit"]!=0:
            failures.append({k:cell[k] for k in ("index","method","mode","n","exit","stderr")})
            continue
        o=cell["observation"]
        assert [o["method"],o["mode"],o["n"]]==timing["plan"][i]
        assert len(o["warm"])==5 and all(len(block)==3 for block in o["warm"])
        assert o["workload_sha256"]==anchors[o["n"],o["mode"]]
        assert o["affinity"]==[timing["core"]] and o["torch_threads"]==1 and o["interop"]==1
        assert o["metadata"]["pair_occurrences"]==12 and o["metadata"]["dtype"]=="torch.float64"
        agg={k:quantiles([statistics.median(t[k] for t in block) for block in o["warm"]])
             for k in ["forward_s","backward_s","combined_s"]}
        assert all(agg[k]["median"]==v for k,v in o["warm_medians"].items())
        peaks={k:d["peak_wset"] for k,d in o["memory"].items()}
        assert peaks["baseline"]<=peaks["after_cold_forward"]<=peaks["after_cold_reverse"]<=peaks["end"]
        rows.append({"index":entry["index"],"n":o["n"],"mode":o["mode"],"method":o["method"],
             "warm":agg,"cold":o["cold"],"launch_to_reap_s":entry["parent_launch_to_reap_s"],
             "logical_bytes":o["metadata"].get("one_final_state_batch_bytes",o["metadata"].get("site_tensor_logical_bytes")),
             "transfer_entries":o["metadata"].get("transfer_entries_before_reduction"),"peak_wset_bytes":peaks,
             "peak_wset_increment_bytes":peaks["end"]-peaks["baseline"],
             "calibration_s":[o["early_calibration_s"],o["late_calibration_s"]],
             "worker_cpu_s":o["cpu_session_s"],"worker_wall_s":o["elapsed_session_s"],
             "cpu_fraction_in_worker_session":o["cpu_session_s"]/o["elapsed_session_s"],
             "selected_cpu_percent":o["selected_cpu_pct"],"system_cpu_percent":o["host_cpu_pct"],
             "other_top":o["other_processes_top_cpu"]})
    assert len(timing["plan"])==len(timing["cells"])==39
    winners=[]
    for n,mode in sorted({(a["n"],a["mode"]) for a in rows}):
        candidates=[a for a in rows if (a["n"],a["mode"])==(n,mode)]
        ranks={}
        for k in ["forward_s","backward_s","combined_s"]:
            ss=sorted([(a["warm"][k]["median"],a["method"]) for a in candidates])
            ranks[k]={"fastest":ss[0][1],"practically_tied_with_best":[method for t,method in ss[1:] if t<=1.1*ss[0][0]],
                      "median_s_by_method":{m:t for t,m in ss},"ratio_to_best":{m:t/ss[0][0] for t,m in ss}}
        winners.append({"n":n,"mode":mode,"warm":ranks,
                        "cold_combined_fastest":min(candidates,key=lambda a:a["cold"]["combined_s"])["method"]})
    calibration=[b for a in rows for b in a["calibration_s"]]
    return {"protocol":timing["protocol"],"code":timing["code"],"core":timing["core"],
            "first_timing_start":timing["start_utc"],"last_timing_end":timing.get("end_utc"),
            "worker_cpu_s_total_excluding_imports":sum(a["worker_cpu_s"] for a in rows),
            "worker_wall_s_total_excluding_imports":sum(a["worker_wall_s"] for a in rows),
            "cells_launch_to_reap_s_total":sum(a["parent_launch_to_reap_s"] for a in timing["cells"]),
            "system_cpu_pct":quantiles([a["system_cpu_percent"] for a in rows]),
            "selected_core_cpu_pct":quantiles([a["selected_cpu_percent"] for a in rows]),
            "worker_cpu_share":quantiles([a["cpu_fraction_in_worker_session"] for a in rows]),
            "peak_increment_MiB":quantiles([a["peak_wset_increment_bytes"]/2**20 for a in rows]),
            "attempted":len(timing["cells"]),"successful":len(rows),"failures":failures,"rows":rows,"winners":winners,
            "calibration":{"first_early_s":rows[0]["calibration_s"][0],"last_late_s":rows[-1]["calibration_s"][1],
                           "all":quantiles(calibration),"late_over_early_by_cell":quantiles([a["calibration_s"][1]/a["calibration_s"][0] for a in rows])},
            "accuracy":{"gate_cells":len(acc["grid"]),"stress_cases":len(acc["stress"]),
                        "max_value_error":max(c["value"]["max_abs"] for a in acc["grid"] for c in a["comparisons"].values()),
                        "max_gradient_error":max(c["vjp"]["max_abs"] for a in acc["grid"] for c in a["comparisons"].values()),
                        "max_scalar_directional_error":max(a.get("scalar_directional_abs_error",0) for a in acc["grid"]),
                        "stress":acc["stress"]}}


def tables(summary,out):
    def write_csv(path,fields,rows):
        with path.open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    rows=[]
    for a in sorted(summary["rows"],key=lambda x:(x["mode"],x["n"],x["method"])):
        d={k:a[k] for k in ["mode","n","method","index","launch_to_reap_s","peak_wset_increment_bytes","system_cpu_percent","selected_cpu_percent"]}
        d.update(baseline_peak_wset_bytes=a["peak_wset_bytes"]["baseline"],end_peak_wset_bytes=a["peak_wset_bytes"]["end"])
        for metric in ["forward_s","backward_s","combined_s"]:
            d["cold_"+metric]=a["cold"][metric]
            for measure in ["median","q25","q75","mad","minimum","maximum"]:
                d["warm_"+metric+"_"+measure]=a["warm"][metric][measure]
        rows.append(d)
    write_csv(out/"timing_memory.csv",list(rows[0]),rows)
    winners=[]
    for a in summary["winners"]:
        rank=a["warm"]["combined_s"]
        winners.append({"mode":a["mode"],"n":a["n"],"warm_winner":rank["fastest"],"within_10_percent":" ".join(rank["practically_tied_with_best"]),
                        "forward_winner":a["warm"]["forward_s"]["fastest"],"reverse_winner":a["warm"]["backward_s"]["fastest"],
                        "cold_winner":a["cold_combined_fastest"],**{name+"_ratio_to_best":rank["ratio_to_best"].get(name) for name in ["analytic","dense","mps"]}})
    write_csv(out/"winners.csv",list(winners[0]),winners)


def plot(summary,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods={"analytic":("#126782","o"),"dense":("#a43820","s"),"mps":("#7356a6","^")}
    fig,axes=plt.subplots(3,3,figsize=(12,9),layout="constrained",sharex="col")
    for j,(mode,title) in enumerate([("f1","One-block fidelity"),("f2","Two-block fidelity"),("p1","First-wire HS product")]):
        for method,(color,marker) in methods.items():
            rows=sorted([a for a in summary["rows"] if a["mode"]==mode and a["method"]==method],key=lambda r:r["n"])
            if not rows:
                continue
            xx=[a["n"] for a in rows]
            for i,cost in enumerate(["forward_s","backward_s"]):
                med=[1000*a["warm"][cost]["median"] for a in rows]
                low=[1000*a["warm"][cost]["q25"] for a in rows]
                hi=[1000*a["warm"][cost]["q75"] for a in rows]
                axes[i,j].plot(xx,med,label=method,color=color,marker=marker,linewidth=1.5)
                axes[i,j].fill_between(xx,low,hi,color=color,alpha=.15)
                axes[i,j].set_yscale("log")
            axes[2,j].plot(xx,[a["peak_wset_increment_bytes"]/2**20 for a in rows],label=method,color=color,marker=marker,linewidth=1.5)
        axes[0,j].set_title(title)
        for i in range(3):
            axes[i,j].set_xscale("log",base=2)
            axes[i,j].set_xticks([2,6,10,24,64],["2","6","10","24","64"])
            axes[i,j].grid(alpha=.2)
        axes[2,j].set_xlabel("Wires")
    axes[0,0].set_ylabel("Live forward (ms)")
    axes[1,0].set_ylabel("Reverse pass (ms)")
    axes[2,0].set_ylabel("Process peak increment (MiB)")
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle("Exact CPU evaluations on six rows and twelve ordered pairs",fontsize=15)
    fig.savefig(out/"width_curves.png",dpi=170,metadata={"Software":"Matplotlib "+matplotlib.__version__})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--plot",action="store_true")
    args=p.parse_args()
    result=summarize(args.raw)
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/"summary.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    tables(result,args.output)
    if args.plot:
        plot(result,args.output)
