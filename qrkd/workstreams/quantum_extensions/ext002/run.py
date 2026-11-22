"""Run the frozen EXT-002 bank atlas in identity, development and late phases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

for env_name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env_name]="1"
import numpy as np
import psutil
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"workstreams/quantum_extensions"))
import check_ext001 as reference
from qrkd import extension_screen as ext
from qrkd.feature_bank import TrajectoryBank,ids_digest,sha256
from shots import shot_grid
from contractions import probe

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
process=psutil.Process()
process.cpu_affinity([max(process.cpu_affinity())])
D1=json.loads((ROOT/"configs/experiments/ext_registry_v1.json").read_text())
METHODS={m["id"]:m for m in json.loads((ROOT/"research/specifications/extensions/EXT-001-R1.json").read_text())["methods"]}
BANKS={"mnist":("BANK-001-B1-MNIST-20261122","88b2a1496257a80b5ab4ad84343c6e687130f4fddfc030eed981ac2a1d341c11",4,8),
       "wiki":("BANK-001-B1-WIKITEXT-20261122-R2","a4eec6e394ff536adbda792145ac19ce12b23f4046cd5517d19027bf6c1365d1",2,4)}
SEEDS=[127,257,521]


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,allow_nan=False,indent=1)
        f.write("\n")


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def draw(keys,seed,count):
    keys=sorted(keys)
    random.Random(seed).shuffle(keys)
    return keys[:count]


def get_bank(args,name):
    folder,digest,_,_=BANKS[name]
    return TrajectoryBank(args.banks/folder,expected_manifest_sha256=digest)


def identities(args):
    result={}
    for name in BANKS:
        bank=get_bank(args,name)
        fit=bank.load("fit",0,purpose="fit")
        dev=bank.load("validation",BANKS[name][2],purpose="validate")
        selected={str(s):draw(dev.keys,s,24) for s in SEEDS}
        if name=="mnist":
            stored=json.loads(bank._file("development_draws.json").read_text())
            assert all(selected[str(x["seed"])]==x["ordered_keys"] for x in stored)
        result[name]=dict(bank_manifest=BANKS[name][1],landmarks=draw(fit.keys,127,8),
                          validation=selected,fit_all_digest=ids_digest(fit.keys))
    save(args.out/"identities.json",dict(freeze=git("rev-parse","HEAD"),dirty=git("status","--porcelain"),banks=result))


def array(t):
    return t.detach().numpy()


def matrix_stats(k):
    v=array(k)
    i,j=np.triu_indices(len(v),1)
    off=v[i,j]
    centered=v-v.mean(0)[None,:]-v.mean(1)[:,None]+v.mean()
    eig=np.linalg.eigvalsh(centered)
    eig_base=np.linalg.eigvalsh(v)
    assert np.max(abs(v-v.T))<1e-9 and eig_base.min()>-1e-9
    return dict(sd=float(off.std()),mean=float(off.mean()),minimum=float(off.min()),maximum=float(off.max()),
                diagonal=array(k.diagonal()).tolist(),centered_spectrum=eig.tolist(),gram_min_eigen=float(eig_base.min()),
                effective_rank=float(eig.sum()**2/max(np.dot(eig,eig),1e-30)))


def pearson(v,y):
    if y is None or np.std(y)==0 or np.std(v)==0:
        return None
    return float(np.corrcoef(v,y)[0,1])


def relgrad(g,ref):
    gn,rn=(float(torch.linalg.vector_norm(v)) for v in (g,ref))
    return dict(relative=float(torch.linalg.vector_norm(g-ref))/max(rn,1e-30),cosine=float((g*ref).sum())/max(gn*rn,1e-30))


def objective(ks,kt,p):
    return torch.nn.functional.smooth_l1_loss(ks[p],kt.detach()[p],beta=1)


def jacobian(a,x):
    return np.stack([array(torch.autograd.grad(a[:,k].sum(),x,retain_graph=True)[0]).reshape(len(x),-1)
                     for k in range(a.shape[1])],1)


def one_cell(name,phase,seed,keys,features,fit,landmark_rows,m,n):
    begin=time.perf_counter()
    positions=[features.keys.index(k) for k in keys]
    x=torch.tensor(features.student[positions],dtype=torch.float64).requires_grad_()
    t=torch.tensor(features.teacher[positions],dtype=torch.float64)
    a,b=(ext.angles(z,n,m["layout"]) for z in (x,t))
    p=tuple(torch.triu_indices(len(keys),len(keys),offset=1))
    true=perm=None
    permutation=[]
    if name=="mnist":
        labels=np.array([features.rows[k]["label"] for k in positions])
        sorted_positions=np.argsort(keys)
        permutation=np.empty(len(keys),dtype=int)
        permutation[sorted_positions]=np.roll(sorted_positions,-max(1,len(keys)//3))
        ordered=labels[permutation]
        i,j=(v.numpy() for v in p)
        true=labels[i]==labels[j]
        perm=ordered[i]==ordered[j]
        permutation=permutation.tolist()
    start=time.perf_counter()
    es,et=(ext.encode(v,m) for v in (a,b))
    ks,kt=(ext.kernel(v,v,m,n) for v in (es,et))
    loss=objective(ks,kt,p)
    assert kt.grad_fn is None and loss.requires_grad
    g=torch.autograd.grad(loss,x,retain_graph=True)[0]
    elapsed=time.perf_counter()-start
    assert torch.isfinite(g).all()
    def correlations(s,t):
        return dict(teacher=pearson(array(t[p]),true),teacher_permuted=pearson(array(t[p]),perm),
                    student=pearson(array(s[p]),true),student_permuted=pearson(array(s[p]),perm))
    out=dict(method=m["id"],width=n,bank=name,phase=phase,step=features.step,seed=seed,keys=keys,
             pairs="all i<j in key order",permuted_label_source_positions=permutation,
             matches=None if true is None else int(true.sum()),teacher_kernel=array(kt[p]).tolist(),
             student_kernel=array(ks[p]).tolist(),teacher=matrix_stats(kt),student=matrix_stats(ks),signal=correlations(ks,kt),
             gradient_rms=float(g.square().mean().sqrt()),gradient_zero_fraction=float((g==0).double().mean()),
             gradient_nonfinite_fraction=0.,raw_feature_norms=[float(z.detach().norm()) for z in (t,x)],
             exact_relation_loss=float(loss.detach()),exact_forward_and_raw_vjp_seconds=elapsed)
    if m["readout"]=="fidelity":
        assert torch.max(abs(ks.diagonal()-1))<1e-10 and torch.max(abs(kt.diagonal()-1))<1e-10
    out["feature_settings"]={"state_entries_per_row":2**n,"two_input_rotations":2*n*m["reps"],"cnots":(n-1)*m["reps"],
                             "explicit_two_state_bytes":32*len(keys)*2**n,"local_pauli_count":0 if m["readout"]=="fidelity" else 3*n+(n-1 if m["readout"]=="hs1zz" else 0)}
    if m["readout"]!="fidelity":
        out["observable_summary"]={k:dict(per_observable_sd=array(v).std(0).tolist(),per_observable_mean=array(v).mean(0).tolist())
                                   for k,v in (("teacher",et),("student",es))}
    # Real-row independent scalar oracle, including true projected diagonals and layout.
    if phase=="validation" and seed==127:
        def ref_state(raw):
            z=raw.tolist()
            pooled=reference.spatial_angles(z,n) if name=="mnist" else reference.flat_angles(z,n)
            return reference.state(pooled,m)
        left,right=ref_state(x[0].detach()),ref_state(x[1].detach())
        err=max(abs(reference.kernel(left,y,m["readout"])-float(ks[0,j].detach())) for j,y in enumerate((left,right)))
        assert err<1e-9,(m["id"],err)
        out["scalar_reference_error"]=err
        if m["criterion"]=="ANCHOR":
            delta=torch.linspace(.01,.04,n)
            v=a.detach().clone()
            v[:,:n]+=delta
            v[:,n:]-=delta
            e=ext.encode(v,m)
            error=float((ext.kernel(e,e,m,n)-ks.detach()).abs().max())
            assert error<1e-10
            out["sum_preserving_yy_error"]=error
    # Two raw directions test live chain including pooling and nonlinear normalization.
    out["finite_differences"]=[]
    for sd in (941,942):
        direction=torch.randn(x.shape,generator=torch.Generator().manual_seed(sd))
        direction/=direction.norm()
        with torch.no_grad():
            def evaluate(z):
                e=ext.encode(ext.angles(z,n,m["layout"]),m)
                return objective(ext.kernel(e,e,m,n),kt,p)
            fd=float((evaluate(x+1e-4*direction)-evaluate(x-1e-4*direction))/2e-4)
        predicted=float((direction*g).sum())
        err=abs(fd-predicted)
        assert err<=1e-6 and (abs(fd)<=1e-5 or err/abs(fd)<=1e-4)
        out["finite_differences"].append([fd,predicted,err])
    if not loss.detach().requires_grad and loss.detach().grad_fn is None:
        out["detached_student_sentinel"]="detected"
    else:
        raise AssertionError("Detached objective escaped gradient sentinel")
    fxs,fxt=(torch.tensor(z,dtype=torch.float64) for z in (fit.student,fit.teacher))
    fa,fb=(ext.angles(z,n,m["layout"]) for z in (fxs,fxt))
    widths=[]
    for z in (fa,fb):
        dist=array(torch.pdist(z))
        widths.append(float(np.median(dist[dist>0])))
    out["classical"]={}
    for kind in ("COS2","RBF","TRIG-SITE","EDGE-TRIG"):
        start=time.perf_counter()
        cs=ext.classical(a,a,m,kind,widths[0]); ct=ext.classical(b,b,m,kind,widths[1])
        cg=torch.autograd.grad(objective(cs,ct,p),x,retain_graph=True)[0]
        out["classical"][kind]=dict(signal=correlations(cs,ct),raw_vjp_rms=float(cg.square().mean().sqrt()),
                                    elapsed_seconds=time.perf_counter()-start,sd_student=float(array(cs[p]).std()),sd_teacher=float(array(ct[p]).std()))
    out["rbf_bandwidth_student_teacher"]=widths
    out["nystrom"]={}
    start=time.perf_counter()
    approx=[]
    for v,f,side in ((es,fa,"student"),(et,fb,"teacher")):
        l=ext.encode(f[landmark_rows],m)
        values,vectors=torch.linalg.eigh(ext.kernel(l,l,m,n))
        keep=values>1e-8
        cross=ext.kernel(v,l,m,n) @ vectors[:,keep] / values[keep].sqrt()
        approx.append(cross @ cross.T)
        out["nystrom"][side+"_retained_rank"]=int(keep.sum())
    ag=torch.autograd.grad(objective(*approx,p),x,retain_graph=True)[0]
    out["nystrom"].update(student_rmse=float((approx[0][p].detach()-ks[p].detach()).square().mean().sqrt()),
                          teacher_rmse=float((approx[1][p].detach()-kt[p]).square().mean().sqrt()),**relgrad(ag,g),
                          forward_and_raw_vjp_including_landmarks_seconds=time.perf_counter()-start,
                          cross_features_bytes=2*len(keys)*8*8,fit_grams_bytes=2*8*8*8)
    if phase=="validation" and seed==127:
        pairloss=torch.nn.functional.smooth_l1_loss(ks[0,1],kt[0,1])
        pairgrad=torch.autograd.grad(pairloss,x,retain_graph=True)[0][:2]
        jac=jacobian(a,x)[:2]
        out["contraction"]=probe(array(a[:2]),array(b[:2]),m,float(ks[0,1].detach()),float(kt[0,1]),
                                 jac,array(pairgrad).reshape(2,-1))
    if name=="mnist" and phase=="validation":
        out["shot_grid"]=shot_grid(x,t,n,m,ks,kt,g,seed)
    out["wall_seconds"]=time.perf_counter()-begin
    out["peak_process_working_set_bytes"]=process.memory_info().peak_wset
    return out


def verify_selection_lock(out):
    from nominate import compute
    directory=ROOT/"workstreams/quantum_extensions/ext002"
    file=out/"nomination.json"
    decision=json.loads(file.read_text())
    # File hashes of a fresh run change because each cell records measured timings.
    # Recompute the full decision (including its raw input digests) in either case.
    if decision!=json.loads(json.dumps(compute(out))):
        raise ValueError("Selection did not reconstruct from the local primary cells")
    if sha256(file)==(directory/"nomination.sha256").read_text().strip():
        return
    scientific={k:v for k,v in decision.items() if k!="inputs"}
    digest=hashlib.sha256(json.dumps(scientific,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if digest!=(directory/"nomination.scientific.sha256").read_text().strip():
        raise ValueError("Replayed nomination changes the frozen scientific decision")


def screen(args,late):
    idpath=args.out/"identities.json"
    identity=json.loads(idpath.read_text())["banks"]
    phase="late" if late else "validation"
    if late:
        verify_selection_lock(args.out)
    for name in BANKS:
        rec=identity[name]
        bank=get_bank(args,name)
        fit=bank.load("fit",0,purpose="fit")
        cohort=bank.load(phase,BANKS[name][3 if late else 2],purpose="late_score" if late else "validate")
        lm=[fit.keys.index(k) for k in rec["landmarks"]]
        batches={39137:draw(cohort.keys,39137,24)} if late else {int(s):k for s,k in rec["validation"].items()}
        for n in (4,8):
            for method_id in D1["cells"+str(n)]:
                m=METHODS[method_id]
                if name=="wiki" and "flat" not in m["views"]:
                    continue
                for seed,keys in batches.items():
                    file=args.out/phase/f"{name}-{n}-{method_id}-{seed}.json"
                    if file.exists():
                        existing=json.loads(file.read_text())
                        assert existing["identity_sha256"]==sha256(idpath) and existing["keys"]==keys
                        continue
                    cell=one_cell(name,phase,seed,keys,cohort,fit,lm,m,n)
                    cell.update(code_commit=git("rev-parse","HEAD"),dirty=git("status","--porcelain"),
                                identity_sha256=sha256(idpath))
                    save(file,cell)
                    print(file.name,round(cell["wall_seconds"],2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["identities","validation","late"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--banks",type=Path,default=Path(r"C:\Users\Ryaan\Desktop\qrkd\artifacts"))
    args=parser.parse_args()
    if args.phase=="identities":
        identities(args)
    else:
        screen(args,args.phase=="late")
