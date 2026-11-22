"""Independent scalar amplitude and separated endpoint derivatives on fresh REV-002 trajectories."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from train import CFG,EN,HERE,Study,apx,bind,build_vision_model,load,model_digest,read,runtime,save,surrogates,values

def nt_state(x,yz):
    if yz:
        blocks=[x[:,2*i:2*i+2,2*j:2*j+2] for i in range(2) for j in range(2)]
        u=np.array([v.mean() for v in blocks]+[np.sqrt(np.mean(v*v)+1e-8) for v in blocks])
        theta=.5*np.pi*np.tanh(u/np.sqrt(1+np.mean(u*u)));a,b=theta[:4],theta[4:]
    else:a=x.flatten().reshape(-1,4).sum(0);b=np.zeros(4)
    bases=[]
    for angle,phase in zip(a,b):
        c,s=np.cos(angle/2),np.sin(angle/2)
        bases.append(np.diag(np.exp(.5j*np.array([-phase,phase])))@np.array([[c,-s],[s,c]]))
    layer=np.array([[1.]])
    for u in bases:layer=np.kron(u,layer)
    state=layer[:,0]
    for repeat in range(2 if yz else 1):
        out=np.empty_like(state)
        for i in range(16):
            target=i
            for bit in range(3):target^=((target>>bit)&1)<<(bit+1)
            out[target]=state[i]
        state=layer@out
    return state

def cap_state(x):
    angles=x.flatten().reshape(-1,4).sum(0)
    cs=np.cos(angles/2);sn=np.sin(angles/2)
    site=np.stack((cs,sn),1)
    for i in range(3):
        l,r=site[i],site[i+1]
        u,sv,vh=np.linalg.svd(np.stack((l[0]*r,l[1]*r[::-1])))
        if (sv[0]**2-sv[1]**2)/sv[0]**2<=1e-10:raise ValueError("Degenerate cap1 FD")
        site[i],site[i+1]=u[:,0],vh[0,:]
    prod=np.array([1.])
    for (p,q),c,s in zip(site,cs,sn):prod=np.kron([c*p-s*q,s*p+c*q],prod)
    return prod

def scalar(x,y,arm,role,maps):
    if arm=="R2-cap1":return abs(np.vdot(cap_state(x),cap_state(y)))**2
    yz=arm.startswith("YZ3");sx=nt_state(x,yz);sy=nt_state(y,yz)
    if yz and arm in ("YZ3-NY16","YZ3-ONLINE16"):
        m=maps[role];lm=m.landmark_states.detach().numpy();v=m.transform.detach().numpy()
        return float(((abs(lm.conj()@sx)**2)@v)@((abs(lm.conj()@sy)**2)@v))
    return abs(np.vdot(sx,sy))**2
def compare(x,y):
    x=x.flatten();y=y.flatten();n=float(y.norm());c=float(x.norm())
    return {"absolute":float((x-y).norm()),"reference_norm":n,"relative":float((x-y).norm())/n if n>1e-14 else None,"cosine":float(x@y)/(n*c) if min(n,c)>1e-14 else None}
def endpoints(tap,pairs,arm,role,maps):
    n=len(pairs)
    x=torch.cat((tap[pairs[:,0]],tap[pairs[:,1]])).double().detach().requires_grad_()
    pp=torch.stack((torch.arange(n,dtype=torch.long),torch.arange(n,dtype=torch.long)+n),1)
    v=values(x,pp,arm,role,maps)
    g=torch.autograd.grad(v.sum(),x)[0]
    return v.detach(),torch.cat((g[:n].flatten(1),g[n:].flatten(1)),1)
def scatter(g,pairs,delta,size):
    z=g.reshape(len(g),2,-1)*(delta[:,None,None]/len(pairs))
    out=torch.zeros(size,z.shape[2],dtype=z.dtype)
    for i in range(2):out.index_add_(0,pairs[:,i],z[:,i])
    return out
def diagnostic(work,model,arm,maps,step,seed):
    ref="R2-exact" if arm.startswith("R2") else "YZ3-exact"
    ids=EN["physical_ids"]["probe"];pairs=torch.tensor([divmod(v,32) for v in EN["probe_pair_flat_indices"]],dtype=torch.long)
    selected=[i for i,(a,b) in enumerate(pairs.tolist()) if a!=b][:3]
    tags={}
    for shifted in (False,True):
        images=work.x(ids,shifted)
        with torch.no_grad():
            inputs={"teacher":work.teacher.forward_features(images)[1],"student":model.forward_features(images)[1]}
        records={};means={};measured={}
        for role,tap in inputs.items():
            true,gold=endpoints(tap,pairs,ref,role,bind(work,ref))
            cur,grad=(true,gold) if ref==arm else endpoints(tap,pairs,arm,role,maps)
            sign=torch.tensor([1 if i%2==0 else -1 for i in range(len(pairs))],dtype=torch.float64)
            derivative=compare(sign[:,None]*grad,sign[:,None]*gold)
            score=float((cur-true).square().mean().sqrt())
            shared=compare(scatter(grad,pairs,sign,32),scatter(gold,pairs,sign,32))
            records[role]={"rmse":score,"max_value_error":float((cur-true).abs().max()),"signed_endpoint_vjp":derivative,"signed_shared_vjp":shared,
                "passes":score<=.02 and derivative["relative"] is not None and derivative["relative"]<=.10 and derivative["cosine"] is not None and derivative["cosine"]>=.95}
            measured[role]=(cur,true,grad,gold)
            if seed==CFG["seeds"][0] and step in (0,64) and shifted and role=="student":
                witness=[]
                for ix in selected:
                    l,r=pairs[ix].tolist();a=tap[l].double().numpy();b=tap[r].double().numpy()
                    xi=np.linspace(-.7,.8,num=a.size).reshape(a.shape);xi/=np.linalg.norm(xi);yi=np.flip(xi).copy()
                    ad=float(grad[ix].numpy()@np.concatenate([xi.flatten(),yi.flatten()]))
                    v=scalar(a,b,arm,role,maps);fds=[float((scalar(a+e*xi,b+e*yi,arm,role,maps)-scalar(a-e*xi,b-e*yi,arm,role,maps))/(2*e)) for e in (1e-5,5e-6)]
                    assert abs(v-float(cur[ix]))<2e-9 and max(abs(ad-f) for f in fds)<4e-6,(arm,step,ix,ad,fds)
                    witness.append({"pair":ix,"coordinate_value_abs":abs(v-float(cur[ix])),"ad":ad,"central_differences":fds})
                records["independent_fd"]=witness
        sk,se,j,je=measured["student"];tk,te,_,_=measured["teacher"]
        records["shared_huber_vjp"]=compare(scatter(j,pairs,(sk-tk).clamp(-1,1),32),scatter(je,pairs,(se-te).clamp(-1,1),32))
        records["joint_numerical_pass"]=records["student"]["passes"] and records["teacher"]["passes"]
        tags["shifted" if shifted else "clean"]=records
    return tags

def main(canonical,raw):
    run=runtime();work=Study(canonical);cells=[];earliest={};same_state=[]
    for seed in CFG["seeds"]:
        first={}
        for arm in CFG["arms"]:
            folder=raw/f"{seed}-{arm}";rec=read(folder/"result.json")
            if "step1_grad_update.pt" in rec["files"]:first[arm]=load(folder/"step1_grad_update.pt")
            if arm=="KD":continue
            for step in CFG["checkpoints"]:
                if str(step) not in rec["states"]:continue
                model=build_vision_model("mnist","student").eval();model.load_state_dict(load(folder/f"step{step}.pt"))
                assert model_digest(model)==rec["states"][str(step)]
                maps=bind(work,arm)
                if arm=="YZ3-ONLINE16" and step>=16:
                    t=max(t for t in [16,32,48] if t<=step)
                    src=load(folder/f"map{t}.pt")
                    maps={r:surrogates.Surrogate("NY",surrogates.STRONG,**m).eval().requires_grad_(False) for r,m in src.items()}
                try:out=diagnostic(work,model,arm,maps,step,seed)
                except apx.CutoffBoundary as e:
                    out={"status":"unavailable_cutoff","row":e.row,"cut":e.cut,"gap":e.gap}
                cells.append({"seed":seed,"arm":arm,"step":step,"result":out})
                if arm=="YZ3-ONLINE16" and step in (16,32,48):
                    before=bind(work,"YZ3-ONLINE16")
                    if step>16:
                        previous=load(folder/f"map{step-16}.pt")
                        before={r:surrogates.Surrogate("NY",surrogates.STRONG,**m).eval().requires_grad_(False) for r,m in previous.items()}
                    same_state.append({"seed":seed,"step":step,"fixed_weights":rec["states"][str(step)],
                        "immediately_before_refit":diagnostic(work,model,arm,before,step,seed),
                        "immediately_after_refit":out})
        for arm,x in first.items():
            ref="R2-exact" if arm.startswith("R2") else "YZ3-exact"
            earliest[f"{seed}/{arm}"]={k:compare(x[k].double(),first[ref][k].double()) for k in ("g","delta")}
    save(raw/"diagnostics.json",{"run":run,"cells":cells,"first_gradients_and_updates":earliest,"same_checkpoint_pre_post_refit":same_state})
    print("diagnostic checkpoints",len(cells))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
