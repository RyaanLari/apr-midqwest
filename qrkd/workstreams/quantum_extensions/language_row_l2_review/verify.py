"""Independent historical row-L2 R1 verification on saved fitting rows only."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import psutil
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"src"))
from qrkd import comparative_language_train as native
from qrkd.language_training import Window

PIN="fefbd6bb6e0fed3913f9923af243dde5573aedad"
RET="15b150d4ad61251d01df7b321b3de80a34089f20"
EDGES=np.array([[0,1],[1,2],[0,1],[2,3]],dtype=np.int64)
EPS=1e-12


def sha(x): return hashlib.sha256(x).hexdigest()


def blob(ref,name): return subprocess.check_output(["git","show",ref+":"+name],cwd=ROOT)


def candidate():
    for n in ("baselines","comparative_language_train","features"):
        path=f"src/qrkd/{n}.py"
        assert (ROOT/path).read_bytes().replace(b"\r\n",b"\n")==blob(PIN,path).replace(b"\r\n",b"\n")
    path="workstreams/classical_baselines/language_row_l2/objective.py"
    raw=blob(PIN,path)
    mod=ModuleType("registered_row_l2_objective")
    exec(compile(raw,path,"exec"),mod.__dict__)
    assert mod.EPSILON==EPS and mod.COEFFICIENT==.025 and list(mod.EDGES)==list(map(tuple,EDGES))
    return mod,sha(raw)


def oracle(raw,edges):
    u=len(raw);bwidth=raw.shape[1]//32
    b=raw.reshape(u,32,bwidth).mean(axis=-1)
    norm=np.linalg.norm(b,axis=-1,keepdims=True)
    z=b/np.maximum(norm,EPS)
    alpha=z.reshape(u,8,4).sum(axis=1)
    left,right=edges.T
    d=alpha[left]-alpha[right]
    c2=np.cos(d/2)**2
    vals=c2.prod(axis=1)
    dw=np.stack([-.5*np.sin(d[:,q])*np.prod(np.delete(c2,q,axis=1),axis=1) for q in range(4)],axis=1)
    def vjp(cot):
        g=np.zeros_like(alpha)
        np.add.at(g,left,cot[:,None]*dw)
        np.add.at(g,right,-cot[:,None]*dw)
        g=np.tile(g,(1,8))
        a=np.empty_like(g)
        outside=(norm[:,0]>=EPS)
        a[~outside]=g[~outside]/EPS
        a[outside]=(g[outside]-z[outside]*np.sum(z[outside]*g[outside],axis=1,keepdims=True))/norm[outside]
        return np.repeat(a/bwidth,bwidth,axis=1)
    return vals,vjp


def dense(raw,edges):
    b=raw.reshape(len(raw),32,-1).mean(-1)
    length=b.norm(dim=-1,keepdim=True)
    z=b/torch.where(length>=EPS,length,torch.full_like(length,EPS))
    a=z.reshape(len(z),8,4).sum(1)
    s=torch.ones((len(raw),1),dtype=raw.dtype)
    for t in a.T:
        v=torch.stack((torch.cos(t*.5),torch.sin(t*.5)),dim=1)
        s=(s[:,:,None]*v[:,None,:]).flatten(start_dim=1)
    for ctrl in range(3):
        perm=[i^(1<<(2-ctrl)) if i&(1<<(3-ctrl)) else i for i in range(16)]
        s=s[:,perm]
    k=s[edges[:,0]]*s[edges[:,1]]
    return k.sum(1).square()


def bins(x): return x.reshape(len(x),32,-1).mean(-1)


def check(mod,s0,t0,ts,tt,dtype):
    # Source pairs can order each role differently. Exact oracle and dense reference use those orders directly.
    s=torch.tensor(s0,dtype=dtype,requires_grad=True);t=torch.tensor(t0,dtype=dtype,requires_grad=True)
    es=torch.as_tensor(ts,dtype=torch.long);et=torch.as_tensor(tt,dtype=torch.long)
    s64=s.detach().double().numpy(); t64=t.detach().double().numpy()
    so,vjp=oracle(s64,ts); to,_=oracle(t64,tt)
    cs=mod.ordered_values(bins(s),es,native.baselines)
    ct=mod.ordered_values(bins(t.detach()),et,native.baselines)
    l=mod.relation_term(bins(s),bins(t),es,et,native.baselines)
    sd=dense(s,ts);td=dense(t.detach(),tt)
    ld=torch.nn.functional.huber_loss(sd,td,delta=1.,reduction="mean")
    ol=float(np.mean((so-to)**2)/2)
    signed=np.linspace(-.7,.9,len(ts))
    cot=torch.tensor(signed,dtype=dtype)
    score_error=max(np.max(abs(v.detach().double().numpy()-w)) for v,w in ((cs,so),(ct,to),(sd,so),(td,to)))
    loss_error=max(abs(l.item()-ol),abs(ld.item()-ol))
    egrad=0.;grad_summaries={}
    for label,f,fd,adj in (("weighted_huber",.025*l,.025*ld,.025*(so-to)/len(ts)),
                           ("signed_score",cs@cot,sd@cot,signed),("zero_weight",0*l,0*ld,np.zeros_like(signed))):
        g,gt=torch.autograd.grad(f,(s,t),retain_graph=True,allow_unused=True)
        gd,tdg=torch.autograd.grad(fd,(s,t),retain_graph=True,allow_unused=True)
        assert gt is None and tdg is None
        exact=vjp(adj)
        gerr=max(np.max(abs(g.detach().double().numpy()-exact)),np.max(abs(gd.detach().double().numpy()-exact)))
        egrad=max(egrad,gerr)
        grad_summaries[label]=dict(l2=float(np.linalg.norm(exact)),abs_error=gerr)
        if label=="zero_weight": assert torch.count_nonzero(g)==0 and torch.count_nonzero(gd)==0
    base=s.square().mean()*.5
    base_grad,=torch.autograd.grad(base,s,retain_graph=True)
    combined_grad,teacher_grad=torch.autograd.grad(base+0*l,(s,t),allow_unused=True)
    assert torch.equal(base_grad,combined_grad) and teacher_grad is None and base_grad.norm()>0
    # Smooth finite difference through raw rows, including the radial normalizer derivative.
    direction=((np.arange(s64.size)*37+19)%101-50).reshape(s64.shape).astype("float64")
    direction/=np.linalg.norm(direction)
    def objective(z): return np.mean((oracle(z,ts)[0]-to)**2)/2
    h=1e-4
    expected=np.sum(vjp((so-to)/len(ts))*direction)
    err_fd=abs((objective(s64+h*direction)-objective(s64-h*direction))/(2*h)-expected)
    factor=np.geomspace(.25,3,len(s64))[:,None]
    inv_error=np.max(abs(oracle(s64*factor,ts)[0]-so))
    tv,tg=(3e-6,3e-7) if dtype==torch.float32 else (1e-11,1e-11)
    assert score_error<=tv and loss_error<=tv and egrad<=tg and err_fd<1e-9 and inv_error<1e-12
    return dict(student_scores=so.tolist(),teacher_scores=to.tolist(),raw_huber=ol,weighted_huber=.025*ol,
                zero_lambda_base_gradient_max_error=0.,scores_error=score_error,loss_error=loss_error,gradient=grad_summaries,
                max_gradient_error=egrad,absolute_fd_error=err_fd,positive_scale_error=inv_error)


def epsilon(mod):
    # Report EPS times VJP and scaled one-sided slopes for floating-point readability.
    unit=torch.zeros(1,32,dtype=torch.float64);unit[0,0]=1
    y=unit.clone();y[0,1]=.75
    residual={}
    for r in (0.,.5,1.,2.):
        x=(unit*(r*EPS)).requires_grad_()
        loss=(y*mod.normalize_rows(x)).sum()
        g,=torch.autograd.grad(loss,x)
        analytic=y.clone()
        if r>=1: analytic=(analytic-(y*unit).sum()*unit)/r
        err=(EPS*g-analytic).abs().max().item()
        assert err<1e-12,(r,err)
        step=EPS*1e-5
        def linear(b): return (y*mod.normalize_rows(b)).sum().item()
        left=EPS*(linear(x.detach())-linear(x.detach()-step*unit))/step
        right=EPS*(linear(x.detach()+step*unit)-linear(x.detach()))/step
        if r==1: assert abs(left-1)<1e-9 and abs(right)<1e-9
        else: assert abs((left+right)/2-analytic[0,0].item())<1e-9
        residual[str(r)]=dict(scale_eps_gradient_first_two=(EPS*g)[0,:2].tolist(),scaled_radial_left=left,scaled_radial_right=right,error=err)
    return residual


def semantic(mod,s,t,raw_meta,retained=None):
    row=Window(**raw_meta)
    pos=native._eligible_positions(row)
    # Extra physical row and trailing time coordinates change sign without affecting the primary objective.
    a=torch.cat([s,torch.full_like(s,3.25)],dim=0).requires_grad_()
    b=torch.cat([t,torch.full_like(t,-1.75)],dim=0).requires_grad_()
    terms,plan=mod.semantic_terms(native,a,b,row)
    if not plan["pairs"]:
        assert terms=={}
        return dict(anchors=len(pos),empty_graph=True)
    active=torch.zeros(a.shape[:2],dtype=torch.bool);active[0,list(pos)]=True
    v=terms["relation"]
    grad,teacher_grad=torch.autograd.grad(v,(a,b),allow_unused=True)
    assert teacher_grad is None and not torch.any(grad[~active])
    assert torch.linalg.vector_norm(grad)>0
    with torch.enable_grad():
        a2=torch.where(active[:,:,None],a.detach(),-1.91*a.detach()).requires_grad_()
        b2=torch.where(active[:,:,None],b.detach(),1.36*b.detach()).requires_grad_()
        v2=mod.semantic_terms(native,a2,b2,row)[0]["relation"]
        g2,t2=torch.autograd.grad(v2,(a2,b2),allow_unused=True)
        assert torch.equal(v,v2) and torch.equal(grad,g2) and t2 is None
    if retained is not None:
        assert list(map(list,plan["pairs"]))==retained["plan"]["pairs"] and plan["keys"]==retained["plan"]["keys"]
        assert abs(v.item()-retained["loss"])<3e-6 and abs(.025*v.item()-retained["weighted_loss"])<3e-6
    return dict(anchors=len(pos),selected_positions=list(pos),edges=len(plan["pairs"]),inactive_hidden_coordinates=int((~active).sum())*a.shape[-1],
                raw_huber=v.item(),weighted_huber=.025*v.item(),inactive_source_perturbation_max=0.,
                teacher_grad_absent=True,retained_agreement=retained is not None)


def main(root):
    mod,source_sha=candidate()
    bankdir=root/"artifacts/geom001-w2-fit-v1"
    inventory=json.loads(blob(RET,"research/evidence/retained/geom001-w2-fit-v1.json"))["files"]
    real={}; files={}
    for seed in (104729,104759):
        bs=f"fit-bank-{seed}.pt";js=f"fit-seed-{seed}.json"
        for name in (bs,js):
            rd=(bankdir/name).read_bytes()
            assert sha(rd)==inventory[name]["sha256"] and len(rd)==inventory[name]["bytes"]
            files[name]=sha(rd)
        bank=torch.load(BytesIO((bankdir/bs).read_bytes()),weights_only=True,map_location="cpu")
        seedrec=json.loads((bankdir/js).read_bytes())
        retained=next(c for c in seedrec["cells"] if c["slot"]==0 and c["arm"]=="normalization")
        s,t=(bank["native_"+k] for k in ("student","teacher"))
        assert s.shape==(1,128,384) and t.shape==(1,128,768) and int(bank["valid_attention"].sum())==128
        record=semantic(mod,s,t,bank["first_row"],retained)
        pos=record["selected_positions"]
        x,y=s[0,pos].numpy(),t[0,pos].numpy()
        permutation=np.array([2,0,3,1])
        role_edges=np.argsort(permutation)[EDGES]
        real[seed]=dict(semantic=record,source_state_sha256=seedrec["anchor_after_one_step_sha256"],
                       fp32=check(mod,x,y[permutation],EDGES,role_edges,torch.float32),
                       fp64=check(mod,x,y,EDGES,EDGES,torch.float64))
    rng=np.random.default_rng(10191)
    s,t=rng.normal(size=(4,96)),rng.normal(size=(4,160))
    s[2]=s[1]  # equality on (1,2) and deliberately different role widths
    synth=check(mod,s,t,EDGES,EDGES,torch.float64)
    assert abs(synth["student_scores"][1]-1)<1e-12 and synth["student_scores"][0]==synth["student_scores"][2]
    # Three, two and one valid predictor offsets. Left overlap and right padding are both unselected.
    fs=torch.tensor(rng.normal(size=(1,10,96)),dtype=torch.float32)
    ft=torch.tensor(rng.normal(size=(1,10,160)),dtype=torch.float32)
    short={}
    for first in (6,7,8):
        short[first]=semantic(mod,fs,ft,dict(document_id="wikitext2:train:synthetic",epoch=0,start=0,first_target=first,ids=tuple(range(9))))
    assert [short[k].get("edges",0) for k in (6,7,8)]==[3,2,0]
    return dict(source_commit=PIN,source_sha256=source_sha,retained_features_commit=RET,retained_file_sha256=files,
                authentic=real,synthetic_unequal_equal_repeated=synth,masked_short_graph=short,
                scaled_epsilon_microprobe=epsilon(mod),cpu_affinity=psutil.Process().cpu_affinity(),torch=str(torch.__version__),
                native_budget=0.025,model_forwards=0,optimizer_steps=0,cuda_initialized=torch.cuda.is_initialized())


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--canonical",type=Path,required=True)
    opts=a.parse_args()
    psutil.Process().cpu_affinity([1]);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(json.dumps(main(opts.canonical),indent=2,sort_keys=True,allow_nan=False))
