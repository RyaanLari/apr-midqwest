"""Independent ideal measurement, shared covariance, gate, accounting and raw-gradient audit."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

GRID=[2,16,64,256,1024,4096,16384,65536]
read=lambda path:json.loads(path.read_bytes())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()


def vectors(theta):
    n=len(theta); bits=(np.arange(16)[:,None]>>np.arange(3,-1,-1))&1
    state=np.zeros((n,16)); state[:,0]=1
    for layer in theta.transpose(1,0,2):
        mat=np.ones((n,16,16))
        for q in range(4):
            out,inp=bits[:,None,q],bits[None,:,q]
            co,si=np.cos(layer[:,q,None,None]/2),np.sin(layer[:,q,None,None]/2)
            mat*=np.where(out==inp,co,np.where(out>inp,si,-si))
        state=np.einsum("bij,bj->bi",mat,state)
        b=np.arange(16)
        state=state[:,b^(b>>1)]
    return state


def obs(t):
    # X_0 after the first directed CNOT equals X_0 X_1 before that gate. Z_0 commutes through.
    return np.column_stack((np.sin(t[:,0])*np.sin(t[:,1]),np.zeros(len(t)),np.cos(t[:,0])))


def pauli_jac(t):
    j=np.zeros((len(t),4,3))
    j[:,0,0]=np.cos(t[:,0])*np.sin(t[:,1]);j[:,1,0]=np.sin(t[:,0])*np.cos(t[:,1]);j[:,0,2]=-np.sin(t[:,0])
    return j


def values(mode,a,b):
    if mode=="p1":
        return (1+(obs(a)*obs(b)).sum(1))/2
    if mode=="f1":
        return np.prod(np.cos((a-b)/2)**2,axis=1)
    left=vectors(np.repeat(a[:,None,:],2,axis=1));right=vectors(np.repeat(b[:,None,:],2,axis=1))
    return ((left*right).sum(1))**2


def native(store,c):
    bank=store/("BANK-001-B1-MNIST-20261122" if c["domain"]=="mnist" else "BANK-001-B1-WIKITEXT-20261122-R2")
    phase,step,mode=c["cohort"],c["step"],c["mode"]
    pp=np.load(bank/(phase+".pairs.npy"))[:64]
    indices,order=np.unique(pp,return_inverse=True);pairs=order.reshape(-1,2); i,j=pairs.T
    assert np.array_equal(c["compact_pair_positions"],pairs)
    rows=read(bank/(phase+".rows.json"))
    assert [[rows[a]["key"],rows[b]["key"]] for a,b in pp]==c["ordered_endpoints"]
    native_width=[];data=[]
    for tag in (f"student_{step:03d}","teacher"):
        with np.load(bank/(phase+"."+tag+".npz")) as z:
            raw=z["values"][indices].astype(float).reshape(len(indices),-1)
            bins=raw if c["domain"]=="mnist" else raw.reshape(len(indices),32,-1).mean(2)
            native_width.append(raw.shape[1]);data.append(bins.reshape(len(indices),-1,4).sum(1))
    s,t=data
    ys=values(mode,s[i],s[j]);yt=values(mode,t[i],t[j])
    deriv=np.zeros((64,2,4));h=1e-5
    for side in (0,1):
        for axis in range(4):
            a,b=s[i].copy(),s[j].copy();z=(a,b)[side]
            z[:,axis]+=h;plus=values(mode,a,b)
            z[:,axis]-=2*h
            deriv[:,side,axis]=(plus-values(mode,a,b))/(2*h)
    force=np.zeros((len(s),4))
    for u,row in enumerate((i,j)):
        np.add.at(force,row,(ys-yt)[:,None]*deriv[:,u,:]/64)
    scale=np.sqrt(native_width[0]/4)/(1 if c["domain"]=="mnist" else native_width[0]/32)
    for a,b in ((c["raw_student_gradient_scale"],scale),(c["exact_student_pair_range"],[ys.min(),ys.max()]),
                (c["exact_teacher_pair_range"],[yt.min(),yt.max()]),(c["results"][0]["true_loss"],.5*np.mean((ys-yt)**2)),
                (c["results"][0]["batch_raw_gradient_norm"],scale*np.linalg.norm(force))):
        assert np.max(np.abs(np.asarray(a)-b))<1e-8,(mode,a,b)
    return s,t,pairs,ys,yt,deriv,scale


def teacher_cov(mode,t,pairs,yt,q):
    n=len(pairs)
    cov=np.zeros((n,n))
    if mode!="p1":
        for p,(a,b) in enumerate(pairs):
            for j,(u,v) in enumerate(pairs):
                if {a,b}=={u,v} and a!=b:
                    cov[p,j]=yt[p]*(1-yt[p])/q
        return cov
    b=obs(t); var=1-b*b
    assert all(i!=j for i,j in pairs)
    for p,(i,j) in enumerate(pairs):
        for k,(u,v) in enumerate(pairs):
            for shared in {i,j}&{u,v}:
                right=j if shared==i else i
                other=v if shared==u else u
                cov[p,k]+=np.sum(b[right]*b[other]*var[shared])/(4*q)
            if {i,j}=={u,v}:
                cov[p,k]+=np.sum(var[i]*var[j])/(2*q*q)
    return cov


def persistent(mode,cell,w):
    s,t,p,ys,yt,j,scale=cell
    cov=teacher_cov(mode,t,p,yt,1024)
    jac=np.zeros((len(p),len(s),4))
    for pair,(i,k) in enumerate(p):
        jac[pair,i]+=j[pair,0]*scale/len(p)
        jac[pair,k]+=j[pair,1]*scale/len(p)
    F=jac.reshape(len(p),-1)
    floor=float(np.sum(cov*(F@F.T)))
    warm=np.array(w["warm_cached"]["per_episode_errors"])**2
    cold=np.array(w["cold_remeasured"]["per_episode_errors"])**2
    # For m independently sampled student updates with one frozen teacher draw,
    # the increase in E||mean error||² is (1-1/m) tr(J Cov[T] J^T).
    observed=float(warm.mean()-cold.mean()); predicted=.9*floor
    se=float(np.sqrt(warm.var(ddof=1)/len(warm)+cold.var(ddof=1)/len(cold)))
    assert abs(observed-predicted)<5*se,(mode,observed,predicted,se)
    for tag,x in (("cold_remeasured",cold),("warm_cached",warm)):
        assert abs(w[tag]["absolute_RMS"]-np.sqrt(x.mean()))<1e-12 and len(x)==32
    return dict(excess_mean_squared_error=observed,expected_persistent_contribution=predicted,monte_carlo_se=se)


def pauli_mc(cell,q,seed):
    s,t,p,ys,yt,j,scale=cell
    i,k=p.T;B=len(s);R=256
    assert np.all(i!=k)
    rng=np.random.default_rng(seed);bs,bt=obs(s),obs(t)
    def read_pauli(v,q):
        return 2*rng.binomial(q,np.clip((v+1)/2,0,1),size=(R,*v.shape))/q-1
    def proj(a):
        return .5*(1+np.sum(a[:,i]*a[:,k],axis=2))
    samples=(proj(read_pauli(bs,q//2))+proj(read_pauli(bs,q//2)))/2
    teacher=(proj(read_pauli(bt,q//2))+proj(read_pauli(bt,q//2)))/2
    opposite=read_pauli(bs,q)
    dh=np.empty((R,B,4,3))
    for wire in range(4):
        delta=np.zeros_like(s);delta[:,wire]=np.pi/2
        dh[:,:,wire,:]=(read_pauli(obs(s+delta),q)-read_pauli(obs(s-delta),q))/2
    g=np.stack((np.einsum("rbwa,rba->rbw",dh[:,i],opposite[:,k]),
                np.einsum("rbwa,rba->rbw",dh[:,k],opposite[:,i])),axis=2)/2
    pair_err=np.linalg.norm((g-j).reshape(R,64,-1),axis=2)/np.linalg.norm(j.reshape(64,-1),axis=1)
    pair_cos=np.sum(g*j,axis=(2,3))/(np.linalg.norm(g.reshape(R,64,-1),axis=2)*np.linalg.norm(j.reshape(64,-1),axis=1)).clip(1e-30)
    est=np.zeros((R,B,4));ref=np.zeros((B,4))
    for a,idx in enumerate((i,k)):
        np.add.at(est,(np.arange(R)[:,None],idx),g[:,:,a]*(samples-teacher)[:,:,None]/64)
        np.add.at(ref,idx,j[:,a]*(ys-yt)[:,None]/64)
    rr=np.linalg.norm(ref)
    cos=(est*ref).sum((1,2))/(np.linalg.norm(est.reshape(R,-1),axis=1)*rr).clip(1e-30)
    gates=[np.quantile(np.abs(samples-ys),.95),np.quantile(np.abs(teacher-yt),.95),np.quantile(pair_err,.95),
           np.quantile(pair_cos,.05),np.sqrt(np.mean(np.sum((est-ref)**2,axis=(1,2))))/rr,np.quantile(cos,.05)]
    ok=max(gates[:2])<=.01 and gates[2]<=.1 and gates[3]>=.95 and gates[4]<=.1 and gates[5]>=.95
    return {"pass":bool(ok),"threshold_statistics":list(map(float,gates))}


def main(store):
    folder=store/"shot001-s1";man=read(folder/"manifest.json");sel=read(folder/"selection.json");warm=read(folder/"warm.json")
    for p,d in man["files_sha256"].items():
        assert sha(folder/p)==d
    assert man["exit_code"]==0 and man["physical_shots"]==0 and not man["code"]["dirty"]
    assert read(store/"shot001-s1-first"/"manifest.json")["exit_code"]==1
    sealed=read(folder/"selection-seal.json");assert sha(folder/"selection.json")==sealed["sha256"]
    assert all(a[0]=="calibration" for a in man["completed_cells"][:12]) and all(a[0]=="audit" for a in man["completed_cells"][12:])
    decisions={}; new_mc={}; limit={}; total=read(folder/"controls.json")["paired_covariance"]["modeled_shots"];replicas=0
    for phase in ("calibration","audit"):
        for path in sorted(folder.glob(phase+"-*.json")):
            c=read(path); mode=c["mode"];domain=c["domain"]; cell=native(store,c)
            s,t,p,ys,yt,g,scale=cell
            distinct=len({tuple(sorted((a,b))) for a,b in p if a!=b});twin=int(np.any(p[:,0]==p[:,1]));n=len(s);r=2 if mode=="f2" else 1
            with np.load(path.with_suffix(".npz")) as saved:
                for record in c["results"]:
                    q,est,model=record["shots"],record["estimator"],record["model"]
                    samples=saved[f"{model}_{est}_{q}"];replicas+=len(samples)
                    p95s,p95t=record["student_p95_abs"],record["teacher_p95_abs"]
                    norm=record["batch_raw_gradient_norm"]; valid=samples[:,5].astype(bool)
                    rms=np.sqrt(np.mean(samples[:,3]**2))/norm
                    cos=np.quantile(samples[valid,4],.05)
                    expected= [samples[:,0].mean(),samples[:,1].mean(),samples[:,2].mean(),rms,cos]
                    actual=[record[k] for k in ("student_signed_bias","teacher_signed_bias","loss_signed_bias","batch_gradient_relative_RMS","batch_gradient_p05_cosine")]
                    assert np.allclose(expected,actual,rtol=2e-12,atol=1e-12)
                    accept=max(p95s,p95t)<=.01 and record["pair_p95_relative_gradient"]<=.1 and record["pair_p05_cosine"]>=.95 and rms<=.1 and cos>=.95
                    assert bool(accept)==record["passes"]
                    a,b=(distinct*(1+4*r*4),distinct) if mode!="p1" else (3*n*(9+int(est=="independent")*(1+twin)),3*n*(1+int(est=="independent")*twin))
                    assert (a,b)==(record["settings"]["student"],record["settings"]["teacher"])
                    assert ((a+b)*q,a*q,(10*a+b)*q)==(record["cold_shots"],record["warm_shots"],record["ten_update_shots"])
                    if model=="physical" and est=="independent":
                        total+=len(samples)*q*(a+b)
                        decisions[phase,domain,c["cohort"],c["step"],mode,q]=accept
            if phase=="audit" and c["cell"] in warm:
                w=warm[c["cell"]];limit[c["cell"]]=persistent(mode,cell,w)
                for key,teacher_uses in (("warm_cached",1),("cold_remeasured",10)):
                    assert w[key]["simulated_shots"]==32*1024*(10*a+teacher_uses*b)
                    total+=w[key]["simulated_shots"]
            if mode=="p1" and phase=="audit":
                chosen=sel[domain][mode]["selected_q"]
                for budget in (chosen,chosen//4):
                    new_mc[c["cell"]+"/"+str(budget)]=pauli_mc(cell,budget,431+budget+c["step"])
    assert total==man["modeled_physical_route_shots_in_study"]
    for domain,r in sel.items():
        for mode,entry in r.items():
            comparable=[q for q in GRID if all(v for (phase,d,cohort,step,m,b),v in decisions.items()
                                    if phase=="calibration" and d==domain and m==mode and b==q)]
            assert comparable==entry["qualifying_q"]
            if entry["selected_q"]:
                assert all(v for (_,d,cohort,step,m,b),v in decisions.items() if d==domain and m==mode and b==entry["selected_q"])
    # Indefinite teacher reuse retains conditional bias. This isolated covariance fixture
    # also tests the correlated off-diagonals of a grouped Pauli table with a second RNG.
    x=np.array([[.6,-.7,0,0],[1.2,.5,0,0],[-.24,2.01,0,0]])
    b=obs(x); rng=np.random.default_rng(4417);rep=196608;q=8
    z=(2*rng.binomial(q,(1+b)/2,size=(rep,3,3))/q)-1
    prod=lambda a,k:.5*(1+(a[:,0]*a[:,k]).sum(1))
    y1,y2=prod(z,1),prod(z,2);samp=float(np.cov(y1,y2)[0,1])
    expect=float(np.sum(b[1]*b[2]*(1-b[0]**2))/(4*q))
    assert abs(samp-expect)<.0003 and abs(expect-read(folder/"controls.json")["paired_covariance"]["expected"])<1e-12
    return {"retained_payloads":len(man["files_sha256"]),"reduced_replicate_rows":replicas,"simulated_shots":total,"real_circuit_cells":len(decisions)//len(GRID),"physical_shots":0,
            "selected":{k:{n:v["selected_q"] for n,v in dd.items()} for k,dd in sel.items()},"selection_sha256":sealed["sha256"],
            "independent_projected_MC":new_mc,"teacher_persistence":limit,
            "shared_pauli_covariance_analytic_simulated":[expect,samp]}


if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1])),indent=2))
