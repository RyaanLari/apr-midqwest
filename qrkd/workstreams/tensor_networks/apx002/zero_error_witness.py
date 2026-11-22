"""Analytic four-wire, depth-two zero-forward-error and optimizer sign counterexample."""
import json
import math
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import approximated_training as a,dense,truncated_mps as tm


def evaluate(arm):
    angle=torch.nn.Parameter(torch.tensor(0.,dtype=torch.float64))
    optimizer=torch.optim.Adam([angle],lr=.001)
    x=torch.stack((torch.stack((angle*0,angle*0,angle,angle*0+math.pi/4)),
                   torch.tensor([0.,0.,math.pi/4,math.pi/2],dtype=angle.dtype)))
    pairs=torch.tensor([[0,1]])
    spec=a.SPECS["f2"]
    diagnostics=tm.pair_values(x.detach(),pairs,spec,tm.TruncationSpec(1)).metadata
    if arm=="cap1":
        k=a.rank_one(x,pairs,spec)[0]
    elif arm=="tm1":
        k=tm.pair_values(x,pairs,spec,tm.TruncationSpec(1)).values[0]
    else:
        k=dense.pair_values(x,pairs,spec).values[0]
    dk=torch.autograd.grad(k,angle,retain_graph=True)[0].item()
    # Fixed constant from the analytic derivative at a=0. Huber(delta=1) target zero.
    cap_d=(1+1/math.sqrt(2))/4
    dense_d=cap_d+math.sqrt(2)/8
    target=(cap_d+dense_d)/8
    objective=torch.nn.functional.huber_loss(k,k.new_zeros(()),delta=1.) + .5*(angle-target).square()
    objective.backward()
    slope=angle.grad.item()
    optimizer.step()
    cuts=[event for row in diagnostics["factorization_events"] for event in row["events"] if event["kind"]=="schmidt_cut"]
    return {"value":k.item(),"dk_da":dk,"objective_gradient":slope,"actual_adam_step":angle.item(),
            "maximum_relative_discard":max(e["discarded_relative_weight"] for e in cuts),
            "minimum_relative_gap":min(e["relative_condition"] for e in cuts)}


if __name__=="__main__":
    torch.set_num_threads(1)
    out={name:evaluate(name) for name in ("dense","cap1","tm1")}
    for record in out.values():
        assert abs(record["value"]-.25)<3e-12 and record["maximum_relative_discard"]<1e-25
    assert abs((out["dense"]["dk_da"]-out["cap1"]["dk_da"])-math.sqrt(2)/8)<3e-12
    assert abs(out["cap1"]["dk_da"]-out["tm1"]["dk_da"])<3e-12
    assert out["dense"]["actual_adam_step"]<0<out["cap1"]["actual_adam_step"]
    print(json.dumps(out,indent=1))
