"""CPU independent amplitude path sum and complex-step raw input Jacobian on real LM taps."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"src"))
from qrkd.features import TokenKey

ADAPTER = "d7369f75fb7cbfb60fa670be99cf1fb8dad92dfc"
SAMPLE = "a68f9abf3dde6f59ff1ceb656414fce697c15443"
SAMPLE_DIR = "workstreams/tensor_networks/milestone1/"
NATIVE_FILE = "workstreams/tensor_networks/language_efficiency/relation.py"
P0 = [(0,1),(1,2),(0,1),(2,3)]
P1 = [(1,0),(0,0),(2,1),(3,0),(1,0),(3,3)]


def blob(commit,path):
    return subprocess.check_output(["git","show",commit+":"+path])


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def group(raw):
    count,width=raw.shape
    return raw.reshape(count,32,width//32).mean(-1).reshape(count,8,4).sum(1)/math.sqrt(32)


def state(theta,depth,omit_prefix=False):
    # Entry [target,source] is the product over four one-wire matrix elements.
    table = np.array([[(i>>q)&1 for q in range(4)] for i in range(16)])
    transitions = np.ones((16,16),dtype=theta.dtype)
    for q in range(4):
        b=table[:,q,None]; a=table[None,:,q]
        transitions*=np.where(a==b,np.cos(theta[q]/2),(b-a)*np.sin(theta[q]/2))
    destination = (np.bitwise_xor.accumulate(table,axis=1) @ np.array([1,2,4,8])).astype(int)
    vector=np.zeros(16,dtype=theta.dtype)
    vector[0]=1
    for layer in range(depth):
        local=transitions @ vector
        if omit_prefix and layer==0:
            vector=local
        else:
            vector=np.empty_like(local)
            vector[destination]=local
    return vector


def values(angles,edges,depth,omit=False):
    vectors=[state(theta,depth,omit) for theta in angles]
    return np.array([(vectors[a] @ vectors[b])**2 for a,b in edges])


def reference(raw,edges,depth):
    angles=group(raw.astype(np.float64))
    base=values(angles,edges,depth)
    jac = np.zeros((len(edges),*angles.shape))
    h=1e-24
    for i in range(len(angles)):
        for q in range(4):
            z=angles.astype(np.complex128)
            z[i,q]+=1j*h
            jac[:,i,q]=values(z,edges,depth).imag/h
    # Any raw coordinate contributes exactly to its bin, then its bin modulo four.
    width=raw.shape[-1]//32
    indices=(np.arange(raw.shape[-1])//width)%4
    return base, jac[:,:,indices]/(math.sqrt(32)*width)


def error(actual,expected):
    actual=np.asarray(actual)
    norm=float(np.linalg.norm(expected))
    absolute=float(np.max(np.abs(actual-expected)))
    return {"absolute_max":absolute,"reference_norm":norm,
            "relative_l2":float(np.linalg.norm(actual-expected)/norm) if norm>1e-20 else None}


def check(adapter,st,te,keys,edges,depth,dtype,backend):
    target_s, jac = reference(st,edges,depth)
    target_t, _ = reference(te,edges,depth)
    residual=target_s-target_t
    coeff=.025*np.clip(residual,-1,1)/len(edges)
    hfit=.025*np.where(abs(residual)<=1,.5*residual**2,abs(residual)-.5).mean()
    signed=np.linspace(-.7,.9,len(edges))
    student=torch.tensor(st,dtype=dtype,requires_grad=True)
    teacher=torch.tensor(te,dtype=dtype,requires_grad=True)
    pairs=torch.tensor(edges,dtype=torch.int64)
    out=adapter.relation(student,teacher,pairs,keys=keys,repetitions=depth,backend=backend)
    checks={"student_value":error(out.student_values.detach(),target_s),
            "teacher_value":error(out.teacher_values.detach(),target_t),
            "weighted_huber":error(out.weighted_huber.detach(),hfit)}
    if out.teacher_values.requires_grad or not out.student_values.requires_grad:
        raise ValueError("incorrect teacher or student gradient path")
    actual_jac=torch.stack([torch.autograd.grad(v,student,retain_graph=True)[0] for v in out.student_values])
    signed_vjp=torch.autograd.grad(out.student_values,student,torch.tensor(signed,dtype=dtype),retain_graph=True)[0]
    sg,tg=torch.autograd.grad(out.weighted_huber,(student,teacher),allow_unused=True)
    checks.update(raw_pair_jacobian=error(actual_jac.numpy(),jac),
                  raw_signed_vjp=error(signed_vjp.numpy(),np.einsum("p,pid->id",signed,jac)),
                  raw_weighted_huber_vjp=error(sg.numpy(),np.einsum("p,pid->id",coeff,jac)))
    tol_val,tol_grad=(1e-11,1e-11) if dtype==torch.float64 else (3e-6,3e-7)
    assert tg is None and sg.norm().item()>0
    assert all(v["absolute_max"] <= (tol_grad if k.startswith("raw_") else tol_val) for k,v in checks.items())
    if depth==2 and backend=="transfer" and dtype==torch.float64:
        broken=adapter.relation(student.detach(),teacher,pairs,keys=keys,repetitions=depth,backend=backend)
        assert not broken.weighted_huber.requires_grad and not broken.student_values.requires_grad
    return {"depth":depth,"dtype":str(dtype),"backend":backend,"ordered_edges":edges,"teacher_adjoint_absent":tg is None,
            "max_value_tolerance":tol_val,"max_gradient_tolerance":tol_grad,"checks":checks}


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    raw=blob(SAMPLE,SAMPLE_DIR+"fit_hidden.npz")
    assert digest(raw)=="508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        st,te=z["student"],z["teacher"]
    keys=[TokenKey(**v) for v in json.loads(blob(SAMPLE,SAMPLE_DIR+"evidence.json"))["keys"]]
    native=blob(ADAPTER,NATIVE_FILE)
    adapter=types.ModuleType("frozen_eff_lm_relation")
    exec(compile(native,NATIVE_FILE,"exec"),adapter.__dict__)
    provenance={}
    for module in ("features","baselines","comparative_relations","analytic","mps","dense"):
        path="src/qrkd/"+module+".py"
        frozen=blob(ADAPTER,path)
        actual=(ROOT/path).read_bytes().replace(bytes([13,10]),bytes([10]))
        assert actual==frozen
        provenance[path]=digest(frozen)
    cells=[check(adapter,st,te,keys,edges,depth,dtype,backend) for edges in (P0,P1)
           for depth in (1,2) for dtype in (torch.float64,torch.float32) for backend in ("dense","transfer","mps")]
    truthful={}
    for depth in (1,2):
        reference_s,j=reference(st,P0,depth)
        reference_t,_=reference(te,P0,depth)
        loss=.025*np.mean((reference_s-reference_t)**2)/2
        reduced=.025*np.mean((reference_s[[0,1,3]]-reference_t[[0,1,3]])**2)/2
        missing=values(group(st.astype(float)),P0,depth,True)
        truthful[str(depth)]={"student_values":reference_s.tolist(),"teacher_values":reference_t.tolist(),
                              "full_weighted_huber":loss,"drop_duplicate_weighted_huber":reduced,
                              "drop_first_staircase_max_value_difference":float(max(abs(reference_s-missing)))}
        assert abs(loss-reduced)>1e-13
        if depth==2:
            assert max(abs(reference_s-missing))>1e-6
    return {"source_adapter":ADAPTER, "source_adapter_sha256":digest(native), "native_digests":provenance,
            "audit_source_keys":keys[0].sample_id,"hidden_archive_sha256":digest(raw),"numpy":np.__version__,
            "torch":torch.__version__,"torch_threads":torch.get_num_threads(),"device":"CPU","controls":truthful,"cells":cells}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
