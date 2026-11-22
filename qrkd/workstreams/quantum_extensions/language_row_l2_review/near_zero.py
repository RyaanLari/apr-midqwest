"""Whole-circuit VJPs at exact zero, below, at and above epsilon (FP64)."""
import json
import numpy as np
import psutil
import torch
from verify import candidate, dense, oracle, EDGES, EPS, native, bins


def replay():
    mod,_=candidate()
    raw=np.zeros((4,32),dtype=np.float64)
    raw[1,0]=.5*EPS
    raw[2,1]=EPS
    raw[3,2]=2*EPS
    y=np.zeros((4,32),dtype=np.float64)
    y[0,0]=1
    y[1,1]=2
    y[2,2:4]=[1,2]
    y[3,3]=-1
    s=torch.tensor(raw,requires_grad=True)
    t=torch.tensor(np.repeat(y,2,axis=1),requires_grad=True)
    e=torch.from_numpy(EDGES)
    sw,back=oracle(raw,EDGES)
    tw,_=oracle(t.detach().numpy(),EDGES)
    learned=mod.ordered_values(bins(s),e,native.baselines)
    target=mod.ordered_values(bins(t.detach()),e,native.baselines)
    ds=dense(s,EDGES)
    dt=dense(t.detach(),EDGES)
    score_err=max(float(np.max(abs(x.detach().numpy()-z))) for x,z in ((ds,sw),(dt,tw),(learned,sw),(target,tw)))
    real=mod.relation_term(bins(s),bins(t),e,e,native.baselines)
    ref=torch.nn.functional.huber_loss(ds,dt,reduction="mean",delta=1.)
    values={}
    weights=np.array([.31,-.43,.27,.71])
    for name,fg,dg,adj in (("signed_pair",learned@torch.tensor(weights),ds@torch.tensor(weights),weights),
                           ("weighted_huber",.025*real,.025*ref,.025*(sw-tw)/len(EDGES))):
        g,gt=torch.autograd.grad(fg,(s,t),allow_unused=True,retain_graph=True)
        gd,gdt=torch.autograd.grad(dg,(s,t),allow_unused=True,retain_graph=True)
        assert gt is None and gdt is None
        exact=EPS*back(adj)
        errs=[float(np.max(abs(EPS*each.detach().numpy()-exact))) for each in (g,gd)]
        magnitudes=np.linalg.norm(exact,axis=1)
        assert all(v>0 for v in magnitudes) and max(errs)<1e-12
        values[name]=dict(max_epsilon_scaled_errors=errs,epsilon_scaled_row_norms=magnitudes.tolist())
    assert score_err<1e-12
    return dict(r_over_epsilon=[0,.5,1,2],max_score_error=score_err,student_scores=sw.tolist(),
                teacher_scores=tw.tolist(),adjoints=values,epsilon=EPS,raw_student_width=32,raw_teacher_width=64)


if __name__=="__main__":
    psutil.Process().cpu_affinity([1])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(replay(),indent=2,allow_nan=False))
