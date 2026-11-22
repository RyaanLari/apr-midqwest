"""Compact independent exact-state check on a retained real fit-only hidden-state bank."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types

os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
import torch

HIST="499ef38726e1a5dcdc48ec95dc27eda24e99893b:workstreams/tensor_networks/milestone1/fit_hidden.npz"
OBJ="fefbd6bb6e0fed3913f9923af243dde5573aedad:workstreams/classical_baselines/language_row_l2/objective.py"
BASE="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e:src/qrkd/baselines.py"
QX="fcfcb91497ef88ab85682723c5c72ef2a493be6d:workstreams/quantum_extensions/language_row_l2_review/"
git=lambda spec:subprocess.check_output(["git","show",spec])
sha=lambda data:hashlib.sha256(data).hexdigest()
EDGES=[[0,1],[1,2],[0,1],[2,3]]


def module(spec,name):
    src=git(spec)
    m=types.ModuleType(name);sys.modules[name]=m
    exec(compile(src,spec,"exec"),m.__dict__)
    return m


def states(x):
    # Analytically continue the real, above-epsilon formula for complex-step derivatives.
    b=x.reshape(len(x),32,-1).mean(axis=-1)
    norm=np.sqrt((b*b).sum(axis=1))
    z=b/np.where(np.real(norm)>=1e-12,norm,1e-12)[:,None]
    angles=z.reshape(len(x),8,4).sum(axis=1)
    indices=np.arange(16)
    bits=(indices[:,None]>>np.arange(3,-1,-1))%2
    local=np.where(bits[None,:,:],np.sin(angles[:,None,:]/2),np.cos(angles[:,None,:]/2))
    pre=np.prod(local,axis=-1)
    # The chronological CNOTs update the ascending target from the updated predecessor.
    end=bits.copy()
    for wire in (1,2,3):end[:,wire]^=end[:,wire-1]
    perm=end@np.array([8,4,2,1])
    return pre[:,np.argsort(perm)]


def independent(s,t,pairs):
    a,b=states(s),states(t)
    fs=np.array([(a[i]@a[j])**2 for i,j in pairs])
    ft=np.array([(b[i]@b[j])**2 for i,j in pairs])
    return fs,ft,.025*.5*np.mean((fs-ft)**2)


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original=git(HIST)
    assert sha(original)=="508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"
    with np.load(io.BytesIO(original)) as x:
        s=x["student"].astype(np.float64);t=x["teacher"].astype(np.float64)
    assert s.shape==(4,384) and t.shape==(4,768)
    qx=json.loads(git(QX+"SOURCE_REVIEW.json"))
    assert qx["decision"]=="accept" and sha(git(QX+"signals.json"))==qx["evidence"][0]["sha256"]
    assert sha(git(OBJ))==qx["evidence"][1]["sha256"]
    obj=module(OBJ,"reviewed_row_objective");base=module(BASE,"native_l2_baselines")
    rows=[]
    for n in (2,3,4):
        pairs=[p for p in EDGES if max(p)<n]
        fs,ft,loss=independent(s,t,pairs)
        probe=s.astype(complex)
        ref=np.zeros_like(s)
        for j in range(n*s.shape[1]):
            probe.flat[j]+=1.e-24j
            ref.flat[j]=np.imag(independent(probe,t,pairs)[2])/1.e-24
            probe.flat[j]=s.flat[j]
        detail={}
        for dtype in (torch.float32,torch.float64):
            st=torch.tensor(s,dtype=dtype,requires_grad=True);te=torch.tensor(t,dtype=dtype,requires_grad=True)
            sp,tt=(v.reshape(4,32,-1).mean(-1) for v in (st,te))
            ep=torch.tensor(pairs,dtype=torch.long)
            target_perm=torch.tensor([3,1,2,0],dtype=torch.long)
            ept=torch.argsort(target_perm)[ep]
            raw=obj.relation_term(sp,tt[target_perm],ep,ept,base)
            weighted=.025*raw
            gs,gt=torch.autograd.grad(weighted,(st,te),allow_unused=True,retain_graph=True)
            assert gt is None
            expected=st.square().mean()
            gbase=torch.autograd.grad(expected,st,retain_graph=True)[0]
            gzero=torch.autograd.grad(expected+0*weighted,st)[0]
            assert torch.equal(gzero,gbase)
            v=abs(weighted.item()-loss)
            e=np.abs(gs.detach().numpy()-ref).max()
            f1=obj.ordered_values(sp,ep,base).detach().numpy()
            f2=obj.ordered_values(tt[target_perm],ept,base).detach().numpy()
            f=max(float(np.max(abs(f1-fs))),float(np.max(abs(f2-ft))))
            assert f < (1e-5 if dtype==torch.float32 else 1e-12)
            assert v < (1e-6 if dtype==torch.float32 else 1e-12)
            assert e < (1e-7 if dtype==torch.float32 else 1e-12)
            detail[str(dtype)]={"weighted_huber_abs":float(v),"raw_gradient_max_abs":float(e),"fidelity_max_abs":f}
        rows.append({"eligible_anchors":n,"ordered_edges":pairs,"weighted_huber":float(loss),"raw_gradient_norm":float(np.linalg.norm(ref)),"errors":detail})
    z=torch.zeros((4,32),dtype=torch.float64)
    z[1,0]=.5e-12;z[2,0]=1e-12;z[3,0]=2e-12;z.requires_grad_(True)
    out=obj.normalize_rows(z)
    radial=torch.autograd.grad(out[:,0].sum(),z,retain_graph=True)[0][:,0].tolist()
    tangent=torch.autograd.grad(out[:,1].sum(),z)[0][:,1].tolist()
    assert radial==[1e12,1e12,0.,0.] and tangent==[1e12,1e12,1e12,.5e12]
    scaled=independent(s*np.array([.6,1.2,4.,.2])[:,None],t,EDGES)[2]
    assert abs(scaled-rows[-1]["weighted_huber"])<1e-15
    return {"archive":HIST,"archived_hidden_sha256":sha(original),"objective":OBJ,"objective_sha256":sha(git(OBJ)),
            "prior_independent_source_review":QX+"SOURCE_REVIEW.json","masks_and_vjps":rows,
            "clamp_radial_derivatives_zero_half_equal_double":radial,"clamp_tangential_derivatives":tangent,
            "row_scaling_value_error":float(abs(scaled-rows[-1]["weighted_huber"])),
            "fitting_steps":0,"transformer_forwards":0,"scoring":0}


if __name__=="__main__":
    Path(sys.argv[1]).write_bytes((json.dumps(run(),indent=2,allow_nan=False)+"\n").encode())
