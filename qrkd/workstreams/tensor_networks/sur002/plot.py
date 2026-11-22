"""Figures derived from the sealed SUR-002 accuracy and raw derivative metrics."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS={"native_clean":"#146a78","native_switch":"#c97220","wide_switch":"#7f5599"}
NAMES={"native_clean":"Native, clean","native_switch":"Native, shifted","wide_switch":"Wider, shifted"}
DISP={"NY16":"16 landmarks","ONLINE16":"16 + refits","NY8":"8 landmarks","MLPVG":"Learned MLP","TRIG":"Analytic R1","COS":"Cosine","KD":"Ordinary KD","DIRECT":"Dense exact"}


def read(path):return json.loads(path.read_bytes())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    result=read(args.out/"summary.json")
    probes=read(args.out/"probe_summary.json")
    fig,axes=plt.subplots(1,2,figsize=(12.8,5),gridspec_kw={"width_ratios":[1,.94]})
    for idx,cond in enumerate(COLORS):
        for i,(arm,label) in enumerate(DISP.items()):
            key=cond+"/"+arm
            if key not in result["quality"]:continue
            r=result["quality"][key]["clean" if cond=="native_clean" else "shifted"]["accuracy"]["versus_struct"]
            lo,hi=np.array(r["tost_90"])*100
            m=r["mean"]*100
            position=i+(idx-1)*.17
            axes[0].errorbar(m,position,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt="o",ms=4,
                             color=COLORS[cond],capsize=2,label=NAMES[cond] if i==0 else None)
            cost=result["costs"][key]
            ref=result["costs"][cond+"/"+cost["reference"]]["marginal"]["mean"]
            vals=np.divide(cost["marginal"]["values"],ref)
            axes[1].plot(vals.mean(),position,"o",ms=4,color=COLORS[cond])
            axes[1].plot([np.min(vals),np.max(vals)],[position,position],color=COLORS[cond],lw=.8)
    axes[0].axvline(0,color="#273139",lw=.9)
    axes[0].axvspan(-1,1,color="#e9eeee",zorder=-2)
    axes[0].set_xlabel("Accuracy difference (percentage points)")
    axes[1].axvline(1,color="#273139",lw=.9)
    axes[1].set_xlabel("Measured trajectory time / mean fastest exact time")
    axes[0].set_title("Held-back accuracy relative to compiled exact",loc="left",fontsize=12)
    axes[1].set_title("Whole-trajectory marginal cost",loc="left",fontsize=12)
    for ax in axes:
        ax.set_yticks(range(len(DISP)),list(DISP.values()) if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center",frameon=False)
    fig.subplots_adjust(top=.81,bottom=.19,left=.12,right=.98,wspace=.12)
    fig.text(.12,.03,"Six paired seeds. Accuracy bars show 90% per-contrast intervals. Cost bars span the observed trajectories. The shaded band is ±1 percentage point.",fontsize=8)
    fig.savefig(args.out/"quality_cost.png",dpi=170,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.9),sharey=True)
    for ax,cond in zip(axes,COLORS):
        for model,color in (("NY16","#a24d22"),("ONLINE16","#14737c")):
            xs=[];means=[];lows=[];highs=[]
            for step in (0,32,64,96,128):
                phases=["initial"] if step==0 else (["before_refresh","after_refresh"] if step in (32,64,96) else ["before_refresh"])
                for phase in phases:
                    view="shifted" if cond!="native_clean" and step>64 else "clean"
                    entry=probes[f"{cond}/ONLINE16/{step}/{phase}/{view}/{model}"]["student_grad_relative"]
                    xs.append(step)
                    means.append(entry["mean"])
                    lows.append(entry["min"])
                    highs.append(entry["max"])
            ax.plot(xs,means,marker="o",ms=3,color=color,label="Fixed landmarks" if model=="NY16" else "Updated landmarks")
            ax.fill_between(xs,lows,highs,alpha=.11,color=color)
        if cond!="native_clean":ax.axvline(64.5,color="#444",ls=":",lw=.9)
        ax.axhline(.1,color="#444",ls="--",lw=.8)
        ax.set_title(NAMES[cond],loc="left")
        ax.set_xticks([0,32,64,96,128])
        ax.set_xlabel("Optimizer updates")
        ax.set_yscale("log")
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Relative raw student Jacobian error")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="upper center",frameon=False)
    fig.subplots_adjust(top=.78,bottom=.24,left=.08,right=.98,wspace=.16)
    fig.text(.08,.035,"Matched diagnostics on the same live refreshed student. Bands span six seeds. Vertical jumps at 32, 64 and 96 show immediate refit effects; dotted lines mark the input change.",fontsize=8)
    fig.savefig(args.out/"gradient_drift.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
