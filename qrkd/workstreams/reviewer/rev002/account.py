"""Compute complete new-trajectory costs, upstream fitting sensitivity and independent weight FD."""
from pathlib import Path
from statistics import mean,stdev
import time
import math
import sys
from scipy.special import stdtrit
import torch
from train import CFG, EN, Study, bind, build_vision_model, h, load, objective, read, runtime, save, tapes

def ci(vals):
    n=len(vals);m=mean(vals)
    width=float(stdtrit(n-1,.975))*stdev(vals)/math.sqrt(n) if n>1 else None
    return {"paired":vals,"mean":m,"ci95":[m-width,m+width] if width is not None else None}

def cost(root,raw):
    prior=root/"artifacts/SUR-001-D1-20261122";manifest=read(prior/"manifest.json");front=read(prior/"frontier.json")["mnist/EXT-YZ3-F-v1"]["NY-refresh/both/fresh"]
    bank=read(root/"artifacts/BANK-001-B1-MNIST-20261122/manifest.json")
    source=read(root/"artifacts"/bank["source_trajectory_run"]/"manifest.json")
    setup=read(raw/"setup.json")
    loadtime=setup["map_provision_wall"]
    provisions={"fit_only":front["cold_candidate_fit_s"]+loadtime,"target_search_and_bank":front["cold_search_s"]+loadtime+bank["elapsed_wall_s"],"whole_survey_source":sum(manifest["evaluation_cell_wall_seconds"].values())+manifest["fit_wall_seconds"]+source["wall_seconds"]+bank["elapsed_wall_s"]+loadtime}
    res={};table={};timings={};counts={}
    for arm in CFG["arms"]:
        values=[]
        for seed in CFG["seeds"]:
            r=read(raw/f"{seed}-{arm}/result.json")
            if r["status"]!="complete":continue
            full=r["full_cell_wall"];opt=sum(u["optimizer_wall"] for u in r["updates"])
            charged=full-r["diagnostic_wall"]-r["checkpoint_serialization_wall"]
            assert charged>0 and full>=charged and .9*opt<=charged
            timings[seed,arm]=charged
            values.append({"seed":seed,"whole_wall":full,"deployment_wall":charged,"optimizer_wall":opt,"first_optimizer_step":r["first_optimizer_wall"],"process_cpu_whole":r["full_cell_cpu"],"checkpoint_wall":r["checkpoint_serialization_wall"],"diagnostic_wall":r["diagnostic_wall"],"online_refit_wall":sum(x["wall"] for x in r["refits"]),"process_peak_rss":r["process_peak_rss"]})
        table[arm]=values
        counts[arm]={"relation_pairs":0 if arm=="KD" else 64*32,"matched_exact_pair_evaluations_both_roles":2*64*32 if arm in ("YZ3-exact","R2-exact","R2-cap2") else 0,"live_Nystrom_cross_kernels":2*64*16*16 if arm in ("YZ3-NY16","YZ3-ONLINE16") else 0,"additional_refit_gram_values":3*2*16*16 if arm=="YZ3-ONLINE16" else 0,"additional_refit_row_encodings":3*2*16 if arm=="YZ3-ONLINE16" else 0}
    for arm in CFG["arms"]:
        ref="YZ3-exact" if arm.startswith("YZ3") else "R2-exact"
        seeds=[s for s in CFG["seeds"] if (s,arm) in timings and (s,ref) in timings]
        savings=[timings[s,ref]-timings[s,arm] for s in seeds]
        if not savings:continue
        unit=mean(savings);ans={"reference":ref,"marginal_savings":ci(savings),"complete_seed_pairs":len(seeds)}
        for key,cold in provisions.items():
            cost=cold if arm in ("YZ3-NY16","YZ3-ONLINE16") else 0.
            ans[key]={"incremental_setup":cost,"integer_point_break_even":max(1,math.ceil(cost/unit)) if unit>0 else None,"net_savings_at_reuse":{str(n):n*unit-cost for n in (1,10,100,1000)}}
        res[arm]=ans
    return {"cold_wall_of_shared_measured_start":setup["full_setup_wall"],"separately_charged_nystrom_provision":provisions,"marginal_and_total":res,"raw_deployment":table,"pair_counts_per_complete_student":counts,"prior_search_original_value_and_vjp_counts":read(prior/"ledger.json")["counts"],"common_teacher_acquisition_seconds":load(root/"artifacts/base002-comparative-teacher-mnist-d1/teacher.pt")["receipt"]["active_wall_s"],"host_peak_scope":"Shared process cumulative peak working set."}

def verify_weight(work,raw):
    seed=CFG["seeds"][0];batch,pairs=tapes(seed);ids=batch[0]
    x=work.x(ids,False).double();y=work.y(ids,"fit");work.teacher.double()
    rows=[]
    for arm in CFG["arms"]:
        folder=raw/f"{seed}-{arm}"
        model=build_vision_model("mnist","student").double();model.load_state_dict(load(folder/"step0.pt"))
        maps=bind(work,arm);v,_,_,_=objective(work,model,x,y,pairs[0],arm,maps)
        # The prediction-head bias has a stable nonzero derivative even under active ReLU sparsity.
        # Choose trunk.conv3 to test the complete task and relation derivative path on an actual weight.
        param=model.trunk.conv3.weight
        direction=torch.sin(torch.arange(param.numel(),dtype=torch.double)+.25).reshape_as(param);direction/=direction.norm()
        grad=torch.autograd.grad(v,param)[0];ad=float((grad*direction).sum());old=param.detach().clone()
        fds=[]
        with torch.no_grad():
            for e in (1e-5,5e-6):
                param.copy_(old+e*direction);a=float(objective(work,model,x,y,pairs[0],arm,maps)[0])
                param.copy_(old-e*direction);b=float(objective(work,model,x,y,pairs[0],arm,maps)[0])
                fds.append((a-b)/(2*e))
            param.copy_(old)
        assert max(abs(ad-f) for f in fds)<3e-6,(arm,ad,fds)
        rows.append({"arm":arm,"parameter":"trunk.conv3.weight","ad":ad,"fd":fds})
    return rows
def main(canonical,raw):
    run=runtime();inventory=cost(canonical,raw);work=Study(canonical);w=verify_weight(work,raw)
    save(raw/"cost_and_weight_fd.json",{"run":run,"resource":inventory,"weight_finite_differences":w})
    print("complete cost and weight-direction checks",len(w))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
