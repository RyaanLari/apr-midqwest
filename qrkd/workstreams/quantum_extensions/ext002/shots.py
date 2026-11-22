"""D1 ideal multinomial/return-test sampler. Every shift changes one gate occurrence."""
import hashlib
import math
import time

import numpy as np
import torch

from qrkd import extension_screen as ext


def npval(x):
    return x.detach().numpy()


def generators(*items):
    digest=hashlib.sha256("/".join(map(str,(811,*items))).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16],"big"))


def setting_counts(B,n,m):
    P=B*(B-1)//2
    G=2*n*m["reps"]
    if m["readout"]=="fidelity":
        return P*(1+4*G),P
    return 3*B*(2+2*G),3*B


def shot_grid(sraw, traw, n, m, exact_s, exact_t, actual_grad, batch_seed):
    start=time.perf_counter()
    B=len(sraw)
    i,j=np.triu_indices(B,1)
    ordered=np.where(~np.eye(B,dtype=bool))
    P=len(i)
    a=ext.angles(sraw,n,m["layout"])
    jac=np.stack([npval(torch.autograd.grad(a[:,k].sum(),sraw,retain_graph=True)[0]).reshape(B,-1)
                  for k in range(2*n)],1)
    site=ext.states(a.detach(),m)
    ts=ext.states(ext.angles(traw,n,m["layout"]),m)
    projected=m["readout"]!="fidelity"
    korder=[]
    shifts=[]
    for r in range(m["reps"]):
        for k in range(2*n):
            korder.append(k)
            data=[]
            for sign in (1,-1):
                v=ext.states(a.detach(),m,(r,k,sign*math.pi/2))
                if projected:
                    data.append(npval(ext.basis_probs(v)))
                else:
                    cross=npval((v.conj() @ site.T).abs().square())
                    data.append(cross[ordered])
            shifts.append(data)
    shifts=np.array(shifts)
    if projected:
        bases_s,bases_t=(npval(ext.basis_probs(v)) for v in (site,ts))
        # Real Pauli expectations. Preserve within-shot Z/ZZ covariance.
        z=ext.shot_features_table(n).numpy().astype(float)
        w=np.concatenate((np.full(3*n,1/(2*n)),np.zeros(n-1)))
        if m["readout"]=="hs1zz":
            w[:3*n]/=2
            w[3*n:]=1/(4*(n-1))
        def features(p,q,rng):
            p=np.maximum(p,0)
            p=p/p.sum(-1,keepdims=True)
            # np.multinomial uses the last entry as the unassigned probability mass.
            counts=rng.multinomial(q,p)
            obs=counts @ z/q
            return np.concatenate((obs[...,0,:n],obs[...,1,:n],obs[...,2,:]),axis=-1)
        def unshifted(p,q,rng):
            f=features(p,q,rng)
            return .5+(f[i]*w*f[j]).sum(-1)
        # Both registered projected readouts have constant offset one half.
    s0,t0=npval(exact_s)[i,j],npval(exact_t)[i,j]
    exact_grad=npval(actual_grad).reshape(B,-1)
    gradnorm=np.linalg.norm(exact_grad)
    assert gradnorm>0
    total_s,total_t=setting_counts(B,n,m)
    all_levels={}
    ideal_reverse=None
    for q in (64,256,1024,4096):
        replicate=[]
        for rep in range(16):
            rng=generators(m["id"],n,batch_seed,q,rep)
            if projected:
                f_s,f_t=unshifted(bases_s,q,rng),unshifted(bases_t,q,rng)
                opposite=features(bases_s,q,rng)
                f_shift=features(shifts,q,rng)
                fd=(f_shift[:,0]-f_shift[:,1])/2
                residual=np.zeros((B,B))
                residual[i,j]=np.clip(f_s-f_t,-1,1)/P
                residual[j,i]=residual[i,j]
                force=(residual@opposite)*w
                per_occurrence=(fd*force[None]).sum(-1)
                if ideal_reverse is None:
                    obs=npval(ext.observations(site))
                    mean_shift=[]
                    for g in shifts:
                        # Construct exact shared-basis Pauli expectations.
                        o=g @ z
                        mean_shift.append(np.concatenate((o[...,0,:n],o[...,1,:n],o[...,2,:]),axis=-1))
                    mean_shift=np.array(mean_shift)
                    d0=(mean_shift[:,0]-mean_shift[:,1])/2
                    res=np.zeros((B,B))
                    res[i,j]=np.clip(s0-t0,-1,1)/P
                    res[j,i]=res[i,j]
                    ideal_reverse=(d0*((res@obs)*w)[None]).sum(-1)
            else:
                f_s=rng.binomial(q,np.clip(s0,0,1))/q
                f_t=rng.binomial(q,np.clip(t0,0,1))/q
                est=rng.binomial(q,np.clip(shifts,0,1))/q
                res=np.zeros((B,B))
                res[i,j]=np.clip(f_s-f_t,-1,1)/P
                res[j,i]=res[i,j]
                d=(est[:,0]-est[:,1])/2
                per_occurrence=(d*res[ordered]).reshape(len(shifts),B,B-1).sum(-1)
                if ideal_reverse is None:
                    res[i,j]=np.clip(s0-t0,-1,1)/P
                    res[j,i]=res[i,j]
                    ideal_reverse=(((shifts[:,0]-shifts[:,1])/2)*res[ordered]).reshape(len(shifts),B,B-1).sum(-1)
            g=np.zeros((B,2*n))
            for h,k in enumerate(korder):
                g[:,k]+=per_occurrence[h]
            raw=np.einsum("bi,bid->bd",g,jac)
            diff=raw-exact_grad
            replicate.append(dict(teacher_mse=float(np.mean((f_t-t0)**2)),student_mse=float(np.mean((f_s-s0)**2)),
                                  teacher_bias=float(np.mean(f_t-t0)),student_bias=float(np.mean(f_s-s0)),
                                  gradient_mse=float(np.mean(diff**2)),grad_rel_squared=float(np.sum(diff**2)/gradnorm**2)))
        avg=lambda k: float(np.mean([v[k] for v in replicate]))
        sr,tr,rel=(math.sqrt(avg(k)) for k in ("student_mse","teacher_mse","grad_rel_squared"))
        all_levels[q]=dict(student_rmse=sr,teacher_rmse=tr,gradient_relative_rms=rel,raw_gradient_rmse=math.sqrt(avg("gradient_mse")),
                           student_bias=avg("student_bias"),teacher_bias=avg("teacher_bias"),replicates=replicate,
                           pass_quality=sr<=.03 and tr<=.03 and rel<=.25,cold_shots=q*(total_s+total_t),
                           ten_use_total=q*(10*total_s+total_t),simulated_shots=16*q*(total_s+total_t))
    g=np.zeros((B,2*n))
    for h,k in enumerate(korder):
        g[:,k]+=ideal_reverse[h]
    shift_error=float(np.max(np.abs(np.einsum("bi,bid->bd",g,jac)-exact_grad)))
    assert shift_error < 1e-8, (m["id"],shift_error)
    return dict(levels=all_levels,settings_student=total_s,settings_teacher=total_t,exact_shift_max_abs_error=shift_error,
                teacher_cache_float64_bytes=8*(B*(4*n-1 if m["readout"]=="hs1zz" else 3*n) if projected else P),
                physical_shots=0,wall_seconds=time.perf_counter()-start)
