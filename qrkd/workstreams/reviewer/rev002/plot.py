"""Print inference and visualize fresh-seed uncertainty in the exact declared units."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def draw(summary,dest):
    data=json.loads(summary.read_bytes());arms=["R2-cap1","R2-cap2","YZ3-NY16","YZ3-ONLINE16"]
    labels=["R2, cap 1","R2, cap 2","YZ3, fixed NY16","YZ3, online NY16"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.65),gridspec_kw={"width_ratios":[1,1.2,1.25]})
    for j,k in enumerate(arms):
        a=data["arm_results"][k]; y=len(arms)-1-j
        jac=a["shifted_final"]["student_relative_jacobian"]; x=jac["mean"]
        axes[0].plot([jac["min"],jac["max"]],[y,y],color="#29777e",lw=2)
        axes[0].plot(x,y,"o",color="#1d5961",ms=6)
        quality=a["quality_comparison"]["accuracy"];m=100*quality["mean"];lo,hi=np.asarray(quality["simultaneous_tost"])*100
        axes[1].plot([lo,hi],[y,y],color="#8f3e23",lw=2)
        axes[1].plot(m,y,"o",color="#733018",ms=6)
        cost=a["cost_comparison"]["marginal_savings"];lo,hi=cost["ci95"]
        axes[2].plot([lo,hi],[y,y],color="#3d597e",lw=2)
        axes[2].plot(cost["mean"],y,"o",color="#243f64",ms=6)
    for ax in axes:
        ax.grid(axis="x",color="#d7dbdd",lw=.65);ax.spines[["top","right","left"]].set_visible(False)
        ax.set_ylim(-.6,3.6);ax.set_yticks(range(4));ax.set_yticklabels([]);ax.tick_params(axis="y",length=0)
    axes[0].set_yticklabels(labels[::-1]);axes[0].axvline(.1,color="#3e6565",ls=":",lw=1)
    axes[1].axvspan(-1,1,color="#e1ece2",zorder=0);axes[1].axvline(0,color="#7a7d78",lw=.7)
    axes[2].axvline(0,color="#7a7d78",lw=.7)
    for ax,title,label in zip(axes,["Final student Jacobian","Shifted-view accuracy","Training time saved"],["Relative error, mean and seed range","Paired difference (pp), adjusted TOST","Seconds per 64 updates, paired 95% CI"]):
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold");ax.set_xlabel(label,fontsize=8)
    fig.suptitle("Independent approximation replication across six fresh MNIST seeds",x=.01,ha="left",fontsize=15)
    fig.subplots_adjust(left=.145,right=.985,bottom=.23,top=.78,wspace=.22)
    fig.savefig(dest,dpi=180,bbox_inches="tight");plt.close(fig)
if __name__=="__main__":draw(Path(sys.argv[1]),Path(sys.argv[2]))
