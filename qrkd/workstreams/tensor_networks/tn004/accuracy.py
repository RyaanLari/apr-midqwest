"""Independent same-kernel gate for every timed shape and numerically delicate cases."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import subprocess
import sys

import mpmath as mp
import torch

from workload import BACKENDS,CFG,signature,specification,workload
from qrkd.path_transfer import two_block_fidelity

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
TOL=CFG["accuracy"]
mp.mp.dps=80


def errors(data,ref):
    error=(data-ref).abs()
    valid=ref.abs()>=TOL["relative_floor"]
    rel=(error[valid]/ref[valid].abs()).max().item() if valid.any() else None
    tiny=error[~valid]
    return {"max_abs":error.max().item(),"max_rel_above_floor":rel,
            "count_below_floor":len(tiny),"max_abs_below_floor":tiny.max().item() if len(tiny) else None}


def gate(n,mode):
    x,p,c,v=workload(n)
    spec=specification(n,mode)
    refname="dense" if n<=CFG["dense_limit"] else "mps"
    reference=BACKENDS[refname]
    k0=reference.pair_values(x,p,spec).values
    g0=reference.input_vjp(x,p,c,spec)
    checks={}
    for name,impl in BACKENDS.items():
        if name=="dense" and n>CFG["dense_limit"]:
            continue
        k=impl.pair_values(x,p,spec).values
        grad=impl.input_vjp(x,p,c,spec)
        ve,ge=errors(k,k0),errors(grad,g0)
        assert ve["max_abs"]<=TOL["atol_value"] and ge["max_abs"]<=TOL["atol_vjp_component"],(n,mode,name,ve,ge)
        assert all(z["max_rel_above_floor"] is None or z["max_rel_above_floor"]<=TOL["relative_tolerance"] for z in [ve,ge]),(n,mode,name,ve,ge)
        checks[name]={"value":ve,"vjp":ge}
    row={"n":n,"mode":mode,"hashes":signature(x,p,c),"anchor":refname,"values":k0.tolist(),
         "vjp_min":g0.min().item(),"vjp_max":g0.max().item(),"comparisons":checks}
    if mode=="f2":
        ang=x.reshape(len(x),2,n).sum(1).tolist()
        tan=v.reshape(len(x),2,n).sum(1).tolist()
        ref=[two_block_fidelity(ang[i],ang[j],tan[i],tan[j]) for i,j in p.tolist()]
        val=max(abs(a-b[0]) for a,b in zip(k0.tolist(),ref))
        direction=abs((v*g0).sum().item()-sum(w*b[1] for w,b in zip(c.tolist(),ref)))
        assert val<=TOL["atol_value"] and direction<=TOL["atol_scalar_direction"]
        row["scalar_value_max_abs_error"]=val
        row["scalar_directional_abs_error"]=direction
    return row


def hp_fidelity(a,b):
    old=[mp.mpf(1),mp.mpf(0),mp.mpf(0),mp.mpf(0)]
    for x,y in zip(a,b):
        l=(mp.cos(x/2),mp.sin(x/2))
        r=(mp.cos(y/2),mp.sin(y/2))
        co,si=mp.cos((y-x)/2),mp.sin((y-x)/2)
        mid=(co,-si,si,co)
        old=[mid[k]*mp.fsum(old[j]*l[(k>>1)^(j>>1)]*r[(k^j)&1] for j in range(4)) for k in range(4)]
    return mp.fsum(old)**2


def stress(mode,kind):
    n=64
    x,_,_,v=workload(n)
    x=x[:2].clone()
    v=v[:2].clone()
    if kind!="broad":
        x.zero_()
        # Only one terminal Ry can act, or only the measured wire for p1.
        column=0 if mode=="p1" else n-1
        theta=math.pi/2 if mode=="f2" else math.pi
        x[1,column]=theta-(1e-8 if kind=="near" else 0.)
    p=torch.tensor([[0,1]])
    one=x.new_tensor([1.])
    spec=specification(n,mode)
    # Sum exact binary64 coordinates in multiprecision before evaluating.
    def mp_angles(rows):
        return [[mp.mpf(row[j])+mp.mpf(row[n+j]) for j in range(n)] for row in rows.tolist()]
    a,b=mp_angles(x)
    da,db=mp_angles(v)
    def value(t):
        aa=[u+t*du for u,du in zip(a,da)]
        bb=[u+t*du for u,du in zip(b,db)]
        if mode=="f2":
            return hp_fidelity(aa,bb)
        if mode=="f1":
            return mp.fprod(mp.cos((j-k)/2)**2 for j,k in zip(aa,bb))
        return (1+mp.cos(aa[0])*mp.cos(bb[0])+mp.sin(aa[0])*mp.sin(bb[0])*mp.sin(aa[1])*mp.sin(bb[1]))/2
    target=value(0)
    derivative=mp.diff(value,mp.mpf(0))
    out={}
    for name in ["analytic","mps"]:
        impl=BACKENDS[name]
        k=impl.pair_values(x,p,spec).values.item()
        g=(impl.input_vjp(x,p,one,spec)*v).sum().item()
        e=abs(mp.mpf(k)-target)
        ge=abs(mp.mpf(g)-derivative)
        assert e<=TOL["atol_value"] and ge<=TOL["atol_scalar_direction"]
        out[name]={"value":k,"directional":g,"value_abs":float(e),"value_rel":float(e/abs(target)) if target else None,
                   "directional_abs":float(ge),"directional_rel":float(ge/abs(derivative)) if derivative else None}
    return {"mode":mode,"fixture":kind,"width":n,"reference_value":mp.nstr(target,56),
            "reference_directional":mp.nstr(derivative,56),"checked":out}


if __name__=="__main__":
    output=Path(sys.argv[1])
    output.mkdir(parents=True,exist_ok=False)
    result={"protocol":CFG["id"],"code":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "start_utc":datetime.now(timezone.utc).isoformat(),"dtype":"float64","mpmath_dps":80,"gate":"running","grid":[],"stress":[]}
    try:
        for n in CFG["widths"]+[3,5,7,65]:
            for mode in CFG["kernels"]:
                result["grid"].append(gate(n,mode))
        for mode in CFG["kernels"]:
            for kind in ["nominal_orthogonal","near","broad"]:
                result["stress"].append(stress(mode,kind))
        result["gate"]="passed"
    finally:
        result["end_utc"]=datetime.now(timezone.utc).isoformat()
        (output/"accuracy.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print("Accuracy gate:",result["gate"],len(result["grid"]),"workloads and",len(result["stress"]),"stress fixtures")
