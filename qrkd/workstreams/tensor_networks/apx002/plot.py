"""Draw paired development differences from the immutable APX-002 reducer output."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_quality(ax,cells,domain,steps,arms,margin):
    names={"dense":"Dense","cap2":"Cap 2","cap1":"Cap 1","mix25":"25%","mix50":"50%",
           "teacher_only":"Teacher","student_only":"Student"}
    factor=100 if domain=="vision" else 1
    ax.axhspan(-margin*factor,margin*factor,color="#edf1f1",zorder=0)
    ax.axhline(0,color="#293e42",linewidth=.8)
    for idx,kernel in enumerate(("f2","p1")):
        off=(-.13,.13)[idx]
        color=("#176e81","#bc501a")[idx]
        for i,arm in enumerate(arms):
            record=cells[f"{domain}.{kernel}.{arm}"]["trajectory"][str(steps)]["quality_delta"]
            values=np.array(record["values"])*factor
            x=np.full(len(values),i+off)+np.linspace(-.04,.04,len(values))
            ax.scatter(x,values,s=10,c=color,alpha=.45,linewidths=0)
            m=record["mean"]*factor
            low,high=np.array(record["ci95"])*factor
            ax.errorbar(i+off,m,yerr=[[max(0,m-low)],[max(0,high-m)]],color=color,fmt="D",
                        markersize=4,capsize=3,lw=1.25,label=("Global fidelity, two blocks","First-wire HS, one block")[idx] if not i else None)
    ax.set_xticks(range(len(arms)),[names[k] for k in arms])
    ax.set_ylabel("Accuracy difference (percentage points)" if domain=="vision" else "NLL difference (nats/token)")
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color="#cbd2d3",linewidth=.4)
    ax.set_axisbelow(True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("summary",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    cells=json.loads(a.summary.read_bytes())["cells"]
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),gridspec_kw={"width_ratios":[1.25,.8,.8]})
    plot_quality(axes[0],cells,"vision",8,["mix25","mix50","teacher_only","student_only","cap1"],.01)
    plot_quality(axes[1],cells,"vision",128,["cap2","cap1"],.01)
    plot_quality(axes[2],cells,"language",8,["cap2","cap1"],.02)
    for ax,title in zip(axes,("MNIST · 8 updates","MNIST · 128 updates","WikiText · 8 updates")):
        ax.set_title(title,loc="left",fontsize=12,fontweight="semibold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.5,.95))
    fig.suptitle("Paired development quality relative to the dense reference",fontsize=16,x=.07,ha="left",y=1.04)
    fig.subplots_adjust(top=.77,bottom=.2,wspace=.4,left=.065,right=.985)
    fig.text(.065,.03,"Dots show paired seeds. Diamonds and intervals show seed means and descriptive 95% Student-t intervals. Shading marks the registered practical margin.",fontsize=8.5)
    fig.savefig(a.output,dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
