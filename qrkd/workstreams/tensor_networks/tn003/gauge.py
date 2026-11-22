"""Supplementary gauge-identity fixture, including a data-dependent invertible gauge."""
import json
import math
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import mps

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
x=torch.tensor([[math.pi/2,0.],[.4,-.3]],dtype=torch.float64,requires_grad=True)
left,right=mps.encode_state(x,2,1)
original=(left[:,0,:,:] @ right[:,:,:,0]).flatten(1)
p=x[:,0]/2+.125
eye,zero=torch.ones_like(p),torch.zeros_like(p)
g=torch.stack((eye,p,zero,eye),1).reshape(2,2,2)
inv=torch.stack((eye,-p,zero,eye),1).reshape(2,2,2)
moved_left=left[:,0,:,:] @ g
moved_right=inv @ right[:,:,:,0]
moved=(moved_left @ moved_right).flatten(1)
def objective(psi):
    return (psi[0]*psi[1]).sum().square()
a,=torch.autograd.grad(objective(original),x,retain_graph=True)
b,=torch.autograd.grad(objective(moved),x)
record={"fixture":"two-wire Bell and generic state; input-dependent shear and its inverse",
        "state_max_abs_error":(original-moved).abs().max().item(),
        "feature_gradient_max_abs_error":(a-b).abs().max().item(),
        "first_site_frobenius_before":left[0].norm().item(),
        "first_site_frobenius_after":moved_left[0].norm().item()}
assert record["state_max_abs_error"]<1e-13 and record["feature_gradient_max_abs_error"]<1e-13
assert abs(record["first_site_frobenius_before"]-record["first_site_frobenius_after"])>.01
print(json.dumps(record,indent=2))
