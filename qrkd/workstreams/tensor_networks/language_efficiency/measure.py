"""Independent full operators, native parity and matched CPU profiling on one real W2 window."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import psutil
proc=psutil.Process()
proc.cpu_affinity([6])
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"src"))
from qrkd.features import TokenKey
from relation import relation

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
SHA="508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7"


def fixture():
    path=HERE.parent/"milestone1/fit_hidden.npz"
    z=json.loads((path.parent/"evidence.json").read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    with np.load(path,allow_pickle=False) as f:
        s,t=(torch.from_numpy(f[k].copy()) for k in ("student","teacher"))
    keys=tuple(TokenKey(**v) for v in z["keys"])
    p=torch.tensor(z["pairs"],dtype=torch.long)
    assert p.tolist()==[[0,1],[1,2],[0,1],[2,3]] and [v.offset for v in keys]==[1,42,85,126]
    return s,t,keys,p


def kron(matrices):
    product=np.ones((1,1))
    for m in matrices:
        product=np.kron(product,m)
    return product


def manual(raw,pairs,r,omit_first_entangler=False):
    data=raw.double().numpy()
    n,width=data.shape
    bin_width=width//32
    wire=(np.arange(width)//bin_width)%4
    # Build the full group-coordinate derivative explicitly on each raw coordinate.
    transform=np.stack([(wire==q)/(bin_width*math.sqrt(32.)) for q in range(4)])
    angles=data@transform.T
    zero=np.eye(16)[:,0]
    circuit_cnot=np.eye(16)
    for i in range(3):
        gate=np.zeros((16,16))
        for k in range(16):
            flip=((k>>(3-i))&1)<<(2-i)
            gate[k^flip,k]=1.
        circuit_cnot=gate@circuit_cnot
    states=[]
    jac=[]
    for row in angles:
        rot=[];drot=[]
        for angle in row:
            c,s=math.cos(angle/2),math.sin(angle/2)
            rot.append(np.array([[c,-s],[s,c]]))
            drot.append(.5*np.array([[-s,-c],[c,-s]]))
        R=kron(rot)
        dR=[kron([drot[k] if k==q else rot[k] for k in range(4)]) for q in range(4)]
        psi=zero.copy()
        deriv=np.zeros((4,16))
        for b in range(r):
            C=np.eye(16) if omit_first_entangler and b==0 else circuit_cnot
            deriv=np.stack([C@(dR[q]@psi+R@deriv[q]) for q in range(4)])
            psi=C@(R@psi)
        states.append(psi);jac.append(deriv)
    values=[];gradients=[]
    for i,j in pairs.tolist():
        v=states[i]@states[j]
        g=np.zeros((n,width))
        g[i]+=(2*v*(jac[i]@states[j]))@transform
        g[j]+=(2*v*(jac[j]@states[i]))@transform
        values.append(v*v);gradients.append(g)
    return np.array(values),np.stack(gradients)


def compare(actual,ref):
    actual=np.asarray(actual)
    norm=float(np.linalg.norm(ref))
    actualnorm=float(np.linalg.norm(actual))
    delta=float(np.linalg.norm(actual-ref))
    return {"max_abs":float(abs(actual-ref).max()),"l2_error":delta,"reference_norm":norm,
            "relative_l2":delta/norm if norm else None,
            "cosine":float(np.vdot(actual,ref)/(norm*actualnorm)) if norm and actualnorm else None}


def parity():
    s,t,keys,p=fixture()
    w=np.linspace(-.7,.9,4)
    data=[]
    for r in (1,2):
        sv,jac=manual(s,p,r)
        tv,_=manual(t,p,r)
        residual=sv-tv
        signed=np.einsum("p,pnd->nd",w,jac)
        reference_loss=.025*np.mean(np.where(abs(residual)<=1,.5*residual**2,abs(residual)-.5))
        reference_gradient=.025*np.einsum("p,pnd->nd",np.clip(residual,-1,1)/len(p),jac)
        if r==2:
            wrong=manual(s,p,2,omit_first_entangler=True)[0]
            difference=float(abs(wrong-sv).max())
            assert difference>1e-4
        for dtype in (torch.float64,torch.float32):
            vtol,gtol=(1e-11,1e-11) if dtype==torch.float64 else (3e-6,3e-7)
            for impl in ("dense","transfer","mps"):
                student=s.to(dtype).detach().requires_grad_()
                teacher=t.to(dtype).detach().requires_grad_()
                z=relation(student,teacher,p,keys=keys,repetitions=r,backend=impl)
                sig=torch.autograd.grad(z.student_values@torch.tensor(w,dtype=dtype),student,retain_graph=True)[0]
                gs,gt=torch.autograd.grad(z.weighted_huber,(student,teacher),allow_unused=True)
                assert gt is None and not z.teacher_values.requires_grad
                checks={"student_values":compare(z.student_values.detach().double().numpy(),sv),
                        "teacher_values":compare(z.teacher_values.double().numpy(),tv),
                        "signed_student_raw_vjp":compare(sig.double().numpy(),signed),
                        "weighted_student_raw_vjp":compare(gs.double().numpy(),reference_gradient),
                        "weighted_loss":compare(z.weighted_huber.detach().double().numpy(),reference_loss)}
                for name,chk in checks.items():
                    assert chk["max_abs"]<=(gtol if "vjp" in name else vtol),(name,chk)
                assert not relation(student.detach(),teacher,p,keys=keys,repetitions=r,backend=impl).weighted_huber.requires_grad
                data.append(dict(repetitions=r,backend=impl,dtype=str(dtype),ordered_student=sv.tolist(),ordered_teacher=tv.tolist(),
                   weights=w.tolist(),weighted_huber=float(reference_loss),checks=checks,detached_teacher=True,
                   detached_student_negative_control=True,value_tolerance=vtol,gradient_tolerance=gtol))
    return {"rows":data,"r2_omit_first_staircase_max_abs_value_error":difference}


def profile_once(s,t,k,p,rep,impl):
    before=time.perf_counter_ns()
    z=relation(s,t,p,keys=k,repetitions=rep,backend=impl)
    after=time.perf_counter_ns()
    torch.autograd.grad(z.weighted_huber,s)
    finished=time.perf_counter_ns()
    return (after-before)*1e-9,(finished-after)*1e-9


def timing():
    sample,teacher,keys,p=fixture()
    rows=[]
    for r in (1,2):
        for dtype in (torch.float32,torch.float64):
            s=sample.to(dtype).detach().requires_grad_();t=teacher.to(dtype)
            backends=("dense","transfer")
            times={k:[] for k in backends}
            for k in backends:
                profile_once(s,t,keys,p,r,k)
            for block in range(10):
                for k in (backends if block%2==0 else backends[::-1]):
                    raw=[profile_once(s,t,keys,p,r,k) for _ in range(16)]
                    f,b=np.mean(raw,axis=0)
                    times[k].append({"forward":float(f),"reverse":float(b),"both":float(f+b)})
            for k in backends:
                rows.append({"repetitions":r,"dtype":str(dtype),"backend":k,"block_means_s":times[k],
                   "median_s":{phase:statistics.median(z[phase] for z in times[k]) for phase in ("forward","reverse","both")}})
    return rows


def memory(r,dtype_name,k):
    s,t,keys,p=fixture()
    dtype=getattr(torch,dtype_name)
    s=s.to(dtype).detach().requires_grad_();t=t.to(dtype)
    peak_pre=proc.memory_info().peak_wset
    working_pre=proc.memory_info().rss
    storage={}
    logical=[]
    def pack(v):
        if v.numel():
            memory=v.untyped_storage()
            storage[(v.device.type,memory.data_ptr())]=memory.nbytes()
        logical.append(v.numel()*v.element_size())
        return v
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value):
        profile_once(s,t,keys,p,r,k)
    m=proc.memory_info()
    return {"repetitions":r,"dtype":dtype_name,"backend":k,"pid":proc.pid,
        "working_set_before_bytes":working_pre,"peak_before_bytes":peak_pre,"peak_after_bytes":m.peak_wset,
        "peak_growth_bytes":m.peak_wset-peak_pre,"working_set_after_bytes":m.rss,
        "autograd_saved_tensor_references":len(logical),"logical_saved_bytes":sum(logical),
        "unique_underlying_saved_storage_bytes":sum(storage.values()),"process_cpu_s":sum(proc.cpu_times()[:2])}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--memory",nargs=3,metavar=("DEPTH","DTYPE","BACKEND"))
    args=p.parse_args()
    if args.memory:
        r,dtype,backend=args.memory
        print(json.dumps(memory(int(r),dtype,backend)),flush=True)
        return
    start=time.perf_counter()
    stamp=datetime.now(timezone.utc).isoformat()
    checks=parity()
    print("passed 12 parity cells",flush=True)
    tt=timing()
    mem=[]
    for r in (1,2):
        for dtype in ("float32","float64"):
            for k in ("dense","transfer"):
                val=subprocess.check_output([sys.executable,"-s","-B","-X","utf8",__file__,"--memory",str(r),dtype,k],text=True)
                mem.append(json.loads(val))
    parent_cpu=sum(proc.cpu_times()[:2])
    measure={"protocol":"EFF-LM-01 exact R2","execution_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "torch":torch.__version__,"numpy":np.__version__,"affinity":proc.cpu_affinity(),"threads":torch.get_num_threads(),
          "pid":proc.pid,"start_utc":stamp,"finish_utc":datetime.now(timezone.utc).isoformat(),"cpu_total_s":parent_cpu+sum(m["process_cpu_s"] for m in mem),
          "wall_after_import_s":time.perf_counter()-start,"fixture_sha256":SHA,"checks":checks,"timing":tt,"memory":mem}
    assert measure["cpu_total_s"]<720.
    args.output.write_bytes((json.dumps(measure,indent=2)+"\n").encode())
    print("complete",measure["cpu_total_s"],measure["wall_after_import_s"],flush=True)


if __name__=="__main__":
    main()
