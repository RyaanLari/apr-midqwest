"""Check the dormant Gaussian foil without loading model or scored records."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from contract import need, sha, load, read


ADAPTER_SHA = "9786a4d2f2e11c55c42c55029be1cf75eb1166d962ac859d53122437ac205949"
FOIL_SHA = "0b70802da6e55ed4a7ab04b1bdb9f94331286f0a38d04edc304dc2cdb68083b0"
ROSTER_SHA = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
OBJECTIVE_SHA = "73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f"
M = 0.0013292435495019404


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("A disallowed hypothetical foil route was admitted")


def analytic(rows, edges, cotangents):
    """Column-independent normalization/quotient and Gaussian derivative."""
    length = np.linalg.norm(rows, axis=1)
    normalized = rows/length[:,None]
    score = np.zeros(len(edges))
    derivatives_z = np.zeros(rows.shape)
    for i, ((u,v),grad) in enumerate(zip(edges,cotangents,strict=True)):
        delta = [sum(normalized[u,q+k]-normalized[v,q+k] for k in range(0,32,4)) for q in range(4)]
        score[i] = math.exp(-sum(d*d for d in delta)/4)
        df = -grad*score[i]*np.asarray(delta)/2
        for k in range(32):
            derivatives_z[u,k] += df[k%4]
            derivatives_z[v,k] -= df[k%4]
    result = (derivatives_z - normalized*np.sum(normalized*derivatives_z,axis=1)[:,None])/length[:,None]
    return score,result


def test_prefix(adapter, roster_path):
    rows = read(roster_path)["confirmation"]
    full = [r["master_seed"] for r in rows]
    pilot_seed = read(roster_path)["pilot"][0]["master_seed"]
    settings = {"mean_effect_nats":-M,"upper95_nats":-1e-9,"authorized_outer_seconds":650.0}
    checks=0
    def call(n,selected,**override):
        return adapter.confirmation_prefix(roster_path,planned_pairs=n,completed_confirmation_seeds=selected,
                                           **{**settings,**override})
    for n in range(8,73):
        selected=full[:n]
        need(call(n,selected)==tuple(full[:8]),"Fixed eligible first-eight sequence changed.")
        for wrong in (selected[::-1],selected[:-1],[pilot_seed,*selected[1:]],
                      [selected[1],*selected[1:]]):
            reject(lambda:call(n,wrong))
            checks+=1
    for changed in (
        {"mean_effect_nats":math.nextafter(-M,math.inf)},
        {"upper95_nats":0.},
        {"mean_effect_nats":float("nan")},
        {"authorized_outer_seconds":0},
        {"upper95_nats":-2*M},
    ):
        reject(lambda:call(8,full[:8],**changed))
        checks+=1
    return {"positive_roster_sizes":65,"rejected_perturbations":checks,"restricted_to_first_eight":True}


def test_numeric(foil, objective, native):
    rng = np.random.default_rng(74601)
    scalar = torch.float64
    raw = rng.normal(size=(4,32))*np.array([.5,2.,1.2,.9])[:,None]
    raw_t = rng.normal(size=(4,32))*np.array([.7,1.3,.6,2.])[:,None]
    live = torch.tensor(raw,dtype=scalar,requires_grad=True)
    teacher = torch.tensor(raw_t,dtype=scalar,requires_grad=True)
    cot = np.array([.31,-.47,.88,-.63])
    rows=[]
    for edge in (
        ((0,1),(1,2),(0,1),(2,3)),
        ((0,1),(1,2),(0,1)),
        ((0,1),(0,1)),
        ((0,0),(1,1)),
    ):
        weights=cot[:len(edge)]
        expected,gradient=analytic(raw,edge,weights)
        pair=torch.tensor(edge,dtype=torch.long)
        vals=foil.pair_values(live,pair,objective)
        ds,=torch.autograd.grad(vals,live,grad_outputs=torch.tensor(weights))
        rt=foil.pair_values(teacher,pair,objective)
        baseline_desired,_=analytic(raw_t,edge,np.zeros(len(edge)))
        gap=expected-baseline_desired
        _,expected_huber_grad=analytic(raw,edge,.025*gap/len(edge))
        effect=.025*foil.relation_term(live,teacher,pair,pair,objective,native.baselines)
        ds_loss,dt_loss=torch.autograd.grad(effect,(live,teacher),allow_unused=True)
        errors={"score_linf":float(np.max(np.abs(vals.detach().numpy()-expected))),
                "teacher_score_linf":float(np.max(np.abs(rt.detach().numpy()-baseline_desired))),
                "signed_gradient_linf":float(np.max(np.abs(ds.numpy()-gradient))),
                "weighted_huber_absolute":abs(effect.item()-.025*float(np.mean(gap**2)/2)),
                "weighted_huber_gradient_linf":float(np.max(np.abs(ds_loss.numpy()-expected_huber_grad)))}
        need(max(errors.values())<1e-12 and dt_loss is None,"Foil score or live/detached role derivative differs.")
        rows.append({"edges":edge,"errors":errors,"teacher_detached":dt_loss is None})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ("native-root","adapter","gaussian","objective","roster"):
        p.add_argument("--"+argument,required=True,type=Path)
    a=p.parse_args()
    for source,expected in ((a.adapter,ADAPTER_SHA),(a.gaussian,FOIL_SHA),(a.objective,OBJECTIVE_SHA),(a.roster,ROSTER_SHA)):
        need(sha(source)==expected,"A reviewed fit-only source input has changed.")
    root=a.native_root.resolve()
    need(subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
         =="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e","Expected exact native comparative executable.")
    sys.path.insert(0,str(root/"src"))
    from qrkd import comparative_language_train as native
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    adapter=load(a.adapter,"dormant_foil_adapter")
    foil=load(a.gaussian,"historical_four_angle_gaussian")
    objective=load(a.objective,"historical_row_l2_objective")
    print(json.dumps({"scope":"dormant source and CPU array only",
                      "roster":test_prefix(adapter,a.roster),
                      "numerical_cases":test_numeric(foil,objective,native),
                      "model_loads":0,"native_applied_updates":0,"development_evaluations":0,
                      "gpu_work":False},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
