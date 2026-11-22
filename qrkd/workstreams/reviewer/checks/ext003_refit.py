"""Rebuild the EXT-003 labels, validation fits and reserved predictions independently."""
import hashlib
import json
import os
from pathlib import Path
import sys
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

root = Path(sys.argv[1])
seeds = [401,503,607,701,809,907,1009,1103]
targets = ["linear","fidelity","local","shuffled","random"]
generic = ["LINEAR","POLY2","RBF-0.5","RBF-1","RBF-2","SITE-F","SITE-HS"]
registered = ["YY-F","YZ-F","YZ-HS"]
lambdas = [1e-9,1e-5,0.01]
run = json.loads((root/"run.json").read_bytes())
for file,digest in run["artifact_sha256"].items():
    assert hashlib.sha256((root/file).read_bytes()).hexdigest() == digest
assert len(run["artifact_sha256"]) == 25


def angles(x):
    return np.pi/2 * np.tanh(x / np.sqrt(1+(x*x).mean(axis=1,keepdims=True)))


def state(a,axis):
    # The whole batch is a column of amplitudes for each bit word. Apply the
    # three CNOT permutations directly in chronological order per upload.
    v=np.zeros((16,len(a)),dtype=complex)
    v[0]=1
    for _ in (0,1):
        for q in range(4):
            lo=np.array([idx for idx in range(16) if (idx>>q)&1 == 0])
            hi=lo+(1<<q)
            th=a[:,q] + (a[:,q+4] if axis=="YY" else 0)
            left,right=v[lo],v[hi]
            c,s=np.cos(th/2),np.sin(th/2)
            low,high=c*left-s*right,s*left+c*right
            if axis=="YZ":
                low=low*np.exp(-0.5j*a[:,q+4])
                high=high*np.exp(0.5j*a[:,q+4])
            v[lo],v[hi]=low,high
        for q in range(3):
            low=[idx for idx in range(16) if (idx>>q)&3 == 1]
            high=[idx+(2<<q) for idx in low]
            v[low],v[high]=v[high],v[low]
    return v.T


def all_kernels(x):
    a=angles(x)
    tr=slice(12,108)
    dist=np.linalg.norm(a[:,None,:]-a[None,:,:],axis=2)
    median=np.median(dist[tr,tr][np.triu_indices(96,1)])
    out={"LINEAR":a@a.T/8}
    out["POLY2"]=(1+out["LINEAR"])**2
    for c in (0.5,1,2):
        out["RBF-"+str(c)]=np.exp(-0.5*(dist/(c*median))**2)
    yz=state(a,"YZ")
    yy=state(a,"YY")
    out["YY-F"]=abs(yy.conj()@yy.T)**2
    out["YZ-F"]=abs(yz.conj()@yz.T)**2
    out["SIM-F"]=out["YZ-F"]
    # Each sampled state has single-qubit Pauli expectations computed from
    # fixed-bit columns rather than the producer's reduced density routines.
    bloch=[]
    for q in range(4):
        lo=np.array([k for k in range(16) if (k>>q)&1==0])
        p,m=yz[:,lo],yz[:,lo+(1<<q)]
        cross=(p.conj()*m).sum(1)
        bloch.extend([2*cross.real,2*cross.imag,(abs(p)**2-abs(m)**2).sum(1)])
    v=np.stack(bloch,axis=1)
    out["YZ-HS"]=(1+v@v.T/4)/2
    out["SIM-HS"]=out["YZ-HS"]
    a0,b=a[:,:4],a[:,4:]
    u=np.cos(a0/2)**2*np.exp(-1j*b)-np.sin(a0/2)**2
    v=np.sin(a0)*np.cos(b/2)*np.exp(0.5j*b)
    single=abs(u[:,None,:].conj()*u[None,:,:]+v[:,None,:].conj()*v[None,:,:])**2
    out["SITE-F"]=single.prod(2)
    out["SITE-HS"]=single.mean(2)
    return out


def fit_all(k,y):
    tr=slice(12,108)
    ybar=y.mean(0)
    primary=k[:,:12]
    primary=primary-primary[tr].mean(0)
    primary/=np.sqrt((primary[tr]**2).sum()/96)
    primal=[]
    for lam in lambdas:
        beta=np.linalg.solve(primary[tr].T@primary[tr]+96*lam*np.eye(12),primary[tr].T@(y-ybar))
        primal.append(primary@beta+ybar)
    c=k[:,tr].copy()
    mu=c[tr].mean(0)
    c=c-mu-c.mean(1,keepdims=True)+mu.mean()
    c/=np.trace(c[tr])/96
    for lam in lambdas:
        coeff=np.linalg.solve(c[tr]+96*lam*np.eye(96),y-ybar)
        primal.append(c@coeff+ybar)
    return np.array(primal)


def audit():
    max_target=max_pred=max_validation=max_score=max_ci=0.
    all_scores={}
    fit_count=0
    strict_min_errors=[]
    for seed in seeds:
        z=np.load(root/f"arrays_{seed}.npz")
        selection=json.loads((root/f"selection_{seed}.json").read_bytes())
        metrics=json.loads((root/f"metrics_{seed}.json").read_bytes())
        assert hashlib.sha256((root/f"selection_{seed}.json").read_bytes()).hexdigest()==metrics["checks"]["selection_sha256_before_reserved"]
        raw=np.concatenate([z["x_"+k] for k in ("anchors","train","validation","reserved")])
        assert raw.shape==(300,8) and len(np.unique(raw,axis=0))==300
        ks=all_kernels(raw)
        for part, sl in (("train",slice(12,108)),("validation",slice(108,172)),("reserved",slice(172,300))):
            perm=z["perm_"+part]
            assert sorted(perm.tolist())==list(range(len(perm))) and np.all(perm!=np.arange(len(perm)))
            assert np.array_equal(z[f"y_{part}_fidelity"][perm],z[f"y_{part}_shuffled"])
            for family,t in (("YZ-F","fidelity"),("YZ-HS","local"),("LINEAR","linear")):
                matrix=angles(raw[sl]) if t=="linear" else ks[family][sl,:12]
                max_target=max(max_target,float(np.max(abs(matrix@z["weights_"+t]-z[f"y_{part}_{t}"]))))
        y,v,hold=[np.stack([z[f"y_{part}_{t}"] for t in targets],1) for part in ("train","validation","reserved")]
        sd=y.std(0)
        for family,k in ks.items():
            pred=fit_all(k,y)
            val=np.sqrt(((pred[:,108:172]-v)**2).mean(1))
            for j,t in enumerate(targets):
                history=selection["train_validation_history"][family][t]
                i=selection["selected_indices"][family][t]
                prescribed=[r["validation_rmse"] for r in history]
                assert i==int(np.argmin(prescribed))
                vgap=float(np.max(abs(val[:,j]-prescribed)))/sd[j]
                max_validation=max(max_validation,vgap)
                if i!=np.argmin(val[:,j]):
                    alternate=int(np.argmin(val[:,j]))
                    delta=float((val[i,j]-val[alternate,j])/sd[j])
                    assert delta<1e-5
                    strict_min_errors.append({"seed":seed,"family":family,"target":t,"locked_index":i,"alternate_index":alternate,
                                              "validation_gap_sd":delta,"prediction_gap_sd":float(np.max(abs(pred[i,172:,j]-pred[alternate,172:,j]))/sd[j])})
                stored=z[f"prediction_{family}_{t}"]
                max_pred=max(max_pred,float(np.max(abs(stored-pred[i,172:,j])))/sd[j])
                score=float(np.sqrt(np.mean((stored-hold[:,j])**2))/sd[j])
                max_score=max(max_score,abs(score-metrics["scores"][family][t]))
                all_scores.setdefault((family,t),[]).append(score)
                fit_count+=6
        for j,t in enumerate(targets):
            score=float(np.sqrt(np.mean((y[:,j].mean()-hold[:,j])**2))/sd[j])
            all_scores.setdefault(("TRAIN-MEAN",t),[]).append(score)
            for portfolio,fs in (("GENERIC-SELECTED",generic),("REG-SELECTED",registered)):
                best=min(fs,key=lambda f:min(r["validation_rmse"] for r in selection["train_validation_history"][f][t]))
                assert best==selection["portfolio"][portfolio][t]
                all_scores.setdefault((portfolio,t),[]).append(all_scores[best,t][-1])
    summary=json.loads((root/"summary.json").read_bytes())
    for (f,t),vals in all_scores.items():
        x=np.array(vals)
        half=2.364624251*np.std(x,ddof=1)/np.sqrt(8)
        interval=summary["mean_reserved_nrmse"][f][t]
        max_ci=max(max_ci,abs(x.mean()-interval["mean"]),abs(x.mean()-half-interval["lo"]),abs(x.mean()+half-interval["hi"]))
    effects={}
    def interval(x):
        mu=float(x.mean())
        half=2.364624251*float(np.std(x,ddof=1))/np.sqrt(8)
        return [mu-half,mu,mu+half]
    for t, f in (("linear","LINEAR"),("fidelity","YZ-F"),("local","YZ-HS")):
        diff=np.array(all_scores["GENERIC-SELECTED",t])-all_scores[f,t]
        ci=interval(diff)
        designated=np.array(all_scores[f,t])
        assert (interval(designated)[2]<0.15) == summary["planted"][t]["learnable"]
        assert (ci[1]>=0.10 and ci[0]>0) == summary["planted"][t]["advantage_over_generic_by_rule"]
        effects["generic_minus_"+t]=ci
    for t in ("shuffled","random"):
        for f in ("GENERIC-SELECTED","REG-SELECTED"):
            delta=np.array(all_scores["TRAIN-MEAN",t])-all_scores[f,t]
            ci=interval(delta)
            assert (-0.15<=ci[0] and ci[2]<=0.15) == summary["nulls"][t][f]["within_practical_null"]
            effects[t+"_"+f+"_mean_minus_portfolio"]=ci
    assert max_target<2e-14 and max_pred<1e-5 and max_validation<1e-5 and max_score<1e-12 and max_ci<1e-12
    return {"seed_count":len(seeds),"labeled_predictions":8*12*5*128,"refit_count":fit_count,
            "alternate_solver_argmins":strict_min_errors,"paired_effects_low_mean_high":effects,"max_truth_error":max_target,
            "max_refit_prediction_error_sd":max_pred,"max_validation_sweep_error_sd":max_validation,
            "max_reserved_nrmse_error":max_score,"max_summary_interval_error":max_ci,"raw_hashes_verified":25}
print(json.dumps(audit(),indent=2))
