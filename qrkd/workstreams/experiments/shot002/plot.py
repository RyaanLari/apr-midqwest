"""Render paired development-quality and update-resolution curves."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=json.loads(a.summary.read_bytes())
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    for ax in axes.flat:
        ax.set_xscale("log",base=2)
        ax.grid(True,axis="both",alpha=.2)
    for col,(kind,title,factor) in enumerate((("mnist","MNIST",100),("wikitext","WikiText-2",1))):
        records=data[kind]["sampled"]
        x=[r["q"] for r in records]
        cov=[r["physical_vs_exact"]["paired_interval"] for r in records]
        y=[r["mean"]*factor for r in cov]
        low=[(r["mean"]-r["lower"])*factor for r in cov]
        high=[(r["upper"]-r["mean"])*factor for r in cov]
        margin=data[kind]["margin"]*factor
        for ax in axes[:,col]:
            ax.set_xticks(x,labels=[f"{q:,}" for q in x])
        axes[0,col].set_title(title)
        axes[0,col].axhspan(-margin,margin,color="#dcece7",alpha=.8,zorder=-3)
        axes[0,col].axhline(0,color="#4c5554",linewidth=1)
        axes[0,col].errorbar(x,y,yerr=(low,high),color="#15677d",fmt="o",capsize=3)
        axes[0,col].set_ylabel("Paired accuracy gain (points)" if col==0 else "Paired NLL decrease (nats/token)")
        for arm,color,title in (("physical","#15677d","Pauli counts"),("gaussian","#9b522b","Matched Gaussian")):
            v=[100*r[f"{arm}_first_update"]["optimizer_update"] for r in records]
            axes[1,col].plot(x,v,"o-",color=color,label=title,linewidth=1.4)
        axes[1,col].set_ylabel("First Adam update difference (%)")
        axes[1,col].set_xlabel("Modeled shots per setting")
    axes[1,1].legend(frameon=False)
    fig.suptitle("Student development outcomes and first-step changes")
    fig.savefig(a.output,dpi=190,facecolor="white")


if __name__=="__main__":
    main()
