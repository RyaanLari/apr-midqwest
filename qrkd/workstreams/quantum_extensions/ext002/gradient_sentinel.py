"""Independent broken-student gradient challenge on a real preregistered batch."""
from pathlib import Path
import argparse
import json
import torch
from run import ROOT,BANKS,METHODS,ext,get_bank,objective,save,git

p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,required=True)
p.add_argument("--banks",type=Path,default=Path(r"C:\Users\Ryaan\Desktop\qrkd\artifacts"))
args=p.parse_args()
cell=get_bank(args,"mnist").load("validation",4,purpose="validate")
keys=json.loads((args.out/"identities.json").read_text())["banks"]["mnist"]["validation"]["127"]
indices=[cell.keys.index(k) for k in keys]
x=torch.tensor(cell.student[indices],dtype=torch.float64).requires_grad_()
teacher=torch.tensor(cell.teacher[indices],dtype=torch.float64).requires_grad_()
m=METHODS["EXT-YZ2-F-v1"]
pairs=tuple(torch.triu_indices(len(x),len(x),1))
def gram(z):
    s=ext.encode(ext.angles(z,4,m["layout"]),m)
    return ext.kernel(s,s,m,4)
# Teacher requires grad deliberately. The exact loss must prevent its gradient.
target=gram(teacher)
def evaluate(student):
    return objective(gram(student),target,pairs)
loss=evaluate(x)
g,t=torch.autograd.grad(loss,(x,teacher),allow_unused=True)
assert t is None and g.norm()>0
direction=g/g.norm()
with torch.no_grad():
    fd=float((evaluate(x+1e-4*direction)-evaluate(x-1e-4*direction))/2e-4)
# Preserve a syntactic autograd edge to defeat a requires_grad-only sentinel.
bad=evaluate(x.detach())+0*x.sum()
broken=torch.autograd.grad(bad,x)[0]
def accepts(grad):
    value=float((grad*direction).sum())
    e=abs(fd-value)
    return e<=1e-6 and (abs(fd)<=1e-5 or e/abs(fd)<=1e-4)
assert accepts(g) and not accepts(broken) and abs(fd)>1e-5
save(args.out/"broken_gradient.json",dict(code_commit=git("rev-parse","HEAD"),method=m["id"],batch=127,student_step=4,
     teacher_requires_grad=True,teacher_derivative=None,broken_loss_requires_grad=bad.requires_grad,
     true_derivative=float((g*direction).sum()),finite_difference=fd,broken_derivative=float((broken*direction).sum()),
     true_pass=accepts(g),broken_pass=accepts(broken)))
