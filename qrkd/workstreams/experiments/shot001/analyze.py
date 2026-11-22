"""Build the SHOT-001 S1 budget curves from the verified raw receipts."""

import argparse
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import statistics
import sys


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def curve_rows(root):
    rows = []
    for location in sorted(root.glob("calibration-*.json")):
        source = read(location)
        for record in source["results"]:
            if record["model"]=="physical" and record["estimator"]=="independent":
                rows.append({**{k:source[k] for k in ("domain","cohort","step","mode")}, **record})
    groups = ("domain","mode","shots")
    key = lambda row:tuple(row[k] for k in groups)
    merged = []
    for tags, checkpoint_rows in groupby(sorted(rows,key=key),key=key):
        r = list(checkpoint_rows)
        if len(r)!=2:
            raise ValueError("Expected two registered calibration checkpoint cells.")
        merged.append({**dict(zip(groups,tags,strict=True)),
            "max_kernel_p95_abs":max(t[k] for t in r for k in ("student_p95_abs","teacher_p95_abs")),
            "max_pair_gradient_p95_relative":max(t["pair_p95_relative_gradient"] for t in r),
            "min_pair_p05_cosine":min(t["pair_p05_cosine"] for t in r),
            "max_batch_gradient_relative_rms":max(t["batch_gradient_relative_RMS"] for t in r),
            "min_batch_p05_cosine":min(t["batch_gradient_p05_cosine"] for t in r),
            "min_batch_gradient_snr":min(t["batch_gradient_snr"] for t in r),
            "max_cold_shots":max(t["cold_shots"] for t in r),
            "both_cells_pass":all(t["passes"] for t in r)})
    return merged


def draw_curves(rows,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"f1":"#8f4d1b","f2":"#145b8c","p1":"#38794a"}
    names = {"f1":"Fidelity R1","f2":"Fidelity R2","p1":"First-wire HS R1"}
    fig, axes = plt.subplots(2,2,figsize=(10,6.7),sharex=True,layout="constrained")
    for col, (domain, title) in enumerate((("mnist","MNIST"),("wikitext","WikiText-2"))):
        for mode, label in names.items():
            v = [r for r in rows if r["domain"]==domain and r["mode"]==mode]
            q = [x["shots"] for x in v]
            axes[0,col].loglog(q,[x["max_kernel_p95_abs"] for x in v],"-o",label=label,
                               color=colors[mode],markersize=3.1,linewidth=1.5,base=2)
            axes[1,col].loglog(q,[x["max_pair_gradient_p95_relative"] for x in v],"-o",
                               color=colors[mode],markersize=3.1,linewidth=1.5,base=2)
        axes[0,col].set_title(title)
        axes[0,col].axhline(.01,color="#54575c",linestyle="--",linewidth=1)
        axes[1,col].axhline(.10,color="#54575c",linestyle="--",linewidth=1)
        axes[1,col].set_xlabel("Simulated shots per setting")
        for axis in axes[:,col]:
            axis.grid(True,which="major",alpha=.2)
    axes[0,0].set_ylabel("95th percentile absolute kernel error")
    axes[1,0].set_ylabel("95th percentile relative pair-gradient error")
    axes[0,1].legend(frameon=False,fontsize=9)
    fig.suptitle("Finite-shot resolution across two development checkpoints",fontsize=14)
    fig.savefig(out/"shot-budget-curves.png",dpi=180,facecolor="white")
    return matplotlib.__version__


def audits(root):
    data = {}
    for path in sorted(root.glob("audit-*.json")):
        cell = read(path)
        r = cell["results"]
        tag = cell["domain"],cell["mode"]
        entry = data.setdefault(tag,{"validation_audit_passes":{},"late_passes":[],"matched_gaussian":{}})
        for x in r:
            if x["estimator"]!="independent":
                continue
            if x["model"]=="physical" and x["passes"]:
                if cell["cohort"]=="validation":
                    key = str(x["shots"])
                    entry["validation_audit_passes"][key] = entry["validation_audit_passes"].get(key,0)+1
                else:
                    entry["late_passes"].append(x["shots"])
            if x["shots"]==1024 and cell["cohort"]=="validation":
                entry["matched_gaussian"].setdefault(x["model"],[]).append(x["batch_gradient_relative_RMS"])
    for _, result in data.items():
        result["matched_gaussian"] = {key:statistics.fmean(v) for key,v in result["matched_gaussian"].items()}
    return {"/".join(key):value for key,value in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--plot",action="store_true")
    args = parser.parse_args()
    manifest = read(args.run/"manifest.json")
    if manifest["exit_code"]!=0 or len(manifest["completed_cells"])!=30:
        raise ValueError("Expected the complete thirty-cell SHOT-001 run.")
    for name,expected in manifest["files_sha256"].items():
        if sha(args.run/name) != expected:
            raise ValueError(f"Raw result digest mismatch: {name}.")
    curves = curve_rows(args.run)
    args.output.mkdir(parents=True,exist_ok=False)
    curves_path = args.output/"shot-budget-curves.csv"
    with curves_path.open("x",encoding="utf-8",newline="") as stream:
        table = csv.DictWriter(stream,fieldnames=list(curves[0]))
        table.writeheader()
        table.writerows(curves)
    plot_version = draw_curves(curves,args.output) if args.plot else None
    receipt = {"raw_manifest_sha256":sha(args.run/"manifest.json"),
               "selection_sha256":sha(args.run/"selection.json"),
               "files_sha256":{p.name:sha(p) for p in args.output.iterdir() if p.is_file()},
               "selection":read(args.run/"selection.json"),"audit":audits(args.run),
               "matplotlib":plot_version,"argv":[sys.executable,"-B","-X","utf8",*sys.argv]}
    with (args.output/"analysis.json").open("x",encoding="utf-8") as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
