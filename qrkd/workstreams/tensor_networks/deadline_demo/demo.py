"""Offline real-row demonstration of the normalized four-wire R1 language kernel."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import dense


def original_rows():
    meta=json.loads((HERE/"fixture.json").read_bytes())
    buf=(HERE/"pair.f32").read_bytes()
    if len(buf)!=9216 or sha256(buf).hexdigest()!=meta["archive_sha256"]:
        raise ValueError("Saved fitting pair failed checksum")
    if sha256((ROOT/"src/qrkd/dense.py").read_bytes()).hexdigest()!=meta["dense_source_sha256"]:
        raise ValueError("Unexpected dense reference source")
    width_s,width_t=384,768
    offset=0; tensors={}
    for role,width in (("student",width_s),("teacher",width_t)):
        rows=[]
        for wanted in meta["role_row_sha256"][role]:
            raw=buf[offset:offset+width*4];offset+=width*4
            if sha256(raw).hexdigest()!=wanted:raise ValueError("Wrong raw tap row")
            rows.append(struct.unpack("<"+str(width)+"f",raw))
        tensors[role]=torch.tensor(rows,dtype=torch.float64,device="cpu",requires_grad=True)
    return meta,tensors


def dense_score(raw):
    # Native SPEC-002 even contiguous bins. The pilot divides each pooled row by its own L2 norm.
    bins=raw.reshape(2,32,-1).mean(dim=-1)
    normalized=F.normalize(bins,p=2,dim=-1,eps=1e-12)
    return dense.pair_values(normalized,torch.tensor([[0,1]]),dense.KernelSpec(4,1,"fidelity")).values[0]


def classical(rows):
    """Independent scalar score and analytical derivative through normalization and raw pooling."""
    width=len(rows[0]); b=width//32
    bins=[[math.fsum(x[i:i+b])/b for i in range(0,width,b)] for x in rows]
    radii=[math.hypot(*x) for x in bins]
    if min(radii)<=1e-12:raise ValueError("Degenerate input outside the selected live demo fixture")
    units=[[v/r for v in x] for x,r in zip(bins,radii)]
    angles=[[math.fsum(u[q::4]) for q in range(4)] for u in units]
    delta=[a-b for a,b in zip(*angles)]
    factors=[math.cos(d/2)**2 for d in delta]
    value=math.prod(factors)
    dq=[-.5*math.sin(d)*math.prod(factors[:q]+factors[q+1:]) for q,d in enumerate(delta)]
    grads=[]
    for side,(u,r) in enumerate(zip(units,radii)):
        du=[dq[j%4]*(1 if side==0 else -1) for j in range(32)]
        radial=math.fsum(a*b for a,b in zip(u,du))
        grads.append([(v-p*radial)/(r*b) for v,p in zip(du,u) for _ in range(b)])
    return value,torch.tensor(grads,dtype=torch.float64)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta,rows=original_rows()
    student,teacher=rows["student"],rows["teacher"]
    s_dense=dense_score(student)
    t_dense=dense_score(teacher.detach())
    s_formula,g_formula=classical(student.detach().tolist())
    t_formula,_=classical(teacher.detach().tolist())
    g_dense,=torch.autograd.grad(s_dense,student,retain_graph=True)
    # This demonstration uses one genuine native edge; its Huber contribution is shown before batch averaging.
    loss=.025*F.huber_loss(s_dense,t_dense,delta=1.)
    gs,gt=torch.autograd.grad(loss,(student,teacher),allow_unused=True)
    expected_loss_grad=.025*max(-1.,min(1.,s_formula-t_formula))*g_formula
    score_error=max(abs(s_dense.item()-s_formula),abs(t_dense.item()-t_formula))
    grad_error=(g_dense-g_formula).abs().max().item()
    loss_error=(gs-expected_loss_grad).abs().max().item()
    norm=float(g_formula.norm())
    h=1e-5
    step=h*g_formula/norm
    with torch.no_grad():
        fd=(dense_score(student+step)-dense_score(student-step)).item()/(2*h)
    assert score_error<=meta["value_abs_tolerance"] and max(grad_error,loss_error)<=meta["raw_gradient_abs_tolerance"]
    assert abs(fd-norm)<=meta["directional_abs_tolerance"] and norm>1e-5 and gs.norm()>0 and gt is None
    print("WikiText-2 fit |",meta["window"]["document_id"],"| predictor offsets",*[k["offset"] for k in meta["keys"]])
    print("Original hidden widths: student 384, teacher 768 | 32 bin means -> row L2 -> 4 wire angles")
    print(f"Student fidelity: dense {s_dense.item():.17g}   classical {s_formula:.17g}")
    print(f"Teacher fidelity: dense {t_dense.item():.17g}   classical {t_formula:.17g}")
    print(f"Maximum fidelity error: {score_error:.3e}   tolerance {meta['value_abs_tolerance']:.1e}")
    print(f"Full student kernel gradient, 2 x 384: max abs difference {grad_error:.3e}   tolerance {meta['raw_gradient_abs_tolerance']:.1e}")
    print(f"Nonzero sensitivity: gradient L2 {norm:.9f}   finite-difference slope {fd:.9f}")
    print(f"Weighted one-edge Huber gradient: max abs difference {loss_error:.3e}   teacher detached {gt is None}")
    print("PASS  |  CPU float64, one block, global fidelity")


if __name__=="__main__":
    main()
