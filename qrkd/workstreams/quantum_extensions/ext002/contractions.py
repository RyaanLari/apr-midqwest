"""Auditable ordered-MPO and star-specific classical contraction witnesses."""
import math
import time

import numpy as np

PAULIS=(np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]))
I=np.eye(2)


def gates(a,m):
    n=len(a)//2
    out=[]
    for u,v in zip(a[:n],a[n:]):
        if m["axes"]=="YY":
            u,v=u+v,0.
        c,s=math.cos(u/2),math.sin(u/2)
        z=np.exp(.5j*v)
        out.append(np.array([[z.conjugate()*c,-z.conjugate()*s],[z*s,z*c]]))
    return out


def path(a,m,cap):
    n=len(a)//2
    sites=[np.array([[[1.],[0.]]],dtype=complex) for _ in range(n)]
    peak=0
    discarded=0.
    bonds=[]
    for _ in range(m["reps"]):
        x=[np.einsum("ij,ljr->lir",u,t) for u,t in zip(gates(a,m),sites)]
        sites=[]
        for q,t in enumerate(x):
            dl,_,dr=t.shape
            nl=1 if q==0 else 2
            nr=1 if q==n-1 else 2
            z=np.zeros((dl,nl,2,dr,nr),dtype=complex)
            for p in range(nl):
                for b in (0,1):
                    if m["edges"]=="open":
                        bit=p^b
                        carry=bit
                    else:
                        bit=b if q==0 else (p^b)
                        carry=b if q==0 else p
                    z[:,p,bit,:,0 if nr==1 else carry]=t[:,b,:]
            sites.append(z.reshape(dl*nl,2,dr*nr))
            peak=max(peak,z.size)
        # Right-orthogonalize before left truncation so discarded singular values have a norm meaning.
        for q in range(n-1,0,-1):
            dl,_,dr=sites[q].shape
            block=sites[q].reshape(dl,2*dr)
            Q,R=np.linalg.qr(block.T)
            sites[q]=Q.T.reshape(-1,2,dr)
            sites[q-1]=np.einsum("lir,rk->lik",sites[q-1],R.T)
        for q in range(n-1):
            dl,_,dr=sites[q].shape
            U,s,V=np.linalg.svd(sites[q].reshape(2*dl,dr),full_matrices=False)
            k=min(cap,len(s))
            discarded+=float(np.sum(s[k:]**2))
            sites[q]=U[:,:k].reshape(dl,2,k)
            sites[q+1]=np.einsum("kr,ris->kis",s[:k,None]*V[:k],sites[q+1])
        bonds.append([v.shape[2] for v in sites[:-1]])
    return sites,dict(peak_single_site_elements=peak,allocated_bonds=bonds,discarded_weight_sum=discarded)


def overlap(a,b,ops):
    e=np.ones((1,1),dtype=complex)
    for q,(x,y) in enumerate(zip(a,b)):
        t=np.einsum("ij,ips->jps",e,x.conj())
        op=ops.get(q)
        if op is not None:
            t=np.einsum("jps,pk->jks",t,op)
        e=np.einsum("jps,jpt->st",t,y)
    return e.item()


def project(s,m):
    n=len(s)
    local=np.array([overlap(s,s,{q:p}).real for p in PAULIS for q in range(n)])
    parity=np.array([overlap(s,s,{q:PAULIS[2],q+1:PAULIS[2]}).real for q in range(n-1)])
    return local,parity


def value(a,b,m,cap,meta=False):
    left,cost=path(a,m,cap)
    right,_=path(b,m,cap)
    n=len(a)//2
    if m["readout"]=="fidelity":
        out=abs(overlap(left,right,{}))**2
    else:
        def normalized_project(s):
            # Truncation can change the norm; normalize the final approximate density.
            norm=overlap(s,s,{}).real
            local,parity=project(s,m)
            return local/norm,parity/norm
        l,p=normalized_project(left)
        r,z=normalized_project(right)
        out=(1+l@r/n)/2
        if m["readout"]=="hs1zz":
            out=(out+(1+p@z/(n-1))/2)/2
    return (float(out),cost) if meta else float(out)


def star(a,b,m):
    # R=2, full fidelity: eliminate each leaf conditional on two hub bits.
    x,y=gates(a,m),gates(b,m)
    total=0j
    for h in (0,1):
        for k in (0,1):
            weight=x[0][h,0].conj()*y[0][k,0]*(x[0].conj().T @ y[0])[h,k]
            for u,v in zip(x[1:],y[1:]):
                t=u[:,0][::-1] if h else u[:,0]
                s=v[:,0][::-1] if k else v[:,0]
                weight*=np.vdot(u@t,v@s)
            total+=weight
    return float(abs(total)**2)


def cone(m,n):
    # Full local SU(2) allowed in YZ; after a basis-changing rotation include every
    # Pauli orientation on an already-reached site. CNOT propagation uses Xcontrol
    # -> Xcontrol Xtarget, Ztarget -> Zcontrol Ztarget before the next local block.
    obs=[(q,p) for q in range(n) for p in ("X","Y","Z")]
    if m["readout"]=="hs1zz":
        obs += [(q,"ZZ") for q in range(n-1)]
    out={}
    for q,p in obs:
        terms={(sum(1<<k for k in ([q] if p in ("X","Y") else [])),
                sum(1<<k for k in ([q,q+1] if p=="ZZ" else [q] if p in ("Z","Y") else [])))}
        sizes=[]
        for _ in range(m["reps"]):
            transformed=set()
            for x,z in terms:
                for t in reversed(range(1,n)):
                    c=t-1 if m["edges"]=="open" else 0
                    x^=((x>>c)&1)<<t
                    z^=((z>>t)&1)<<c
                transformed.add((x,z))
            mask=0
            for x,z in transformed:
                mask |= x|z
            sizes.append(mask.bit_count())
            # Only union after subsequent CNOT layers is required; each orientation on one
            # occupied site witnesses possible support somewhere in a Pauli sum.
            terms={(1<<i,0) for i in range(n) if mask&(1<<i)} | {(0,1<<i) for i in range(n) if mask&(1<<i)}
        out[f"{p}{q}"]=sizes
    return out


def probe(a,t,m,ref_s,ref_t,raw_jac,ref_raw):
    start=time.perf_counter()
    rows=[]
    for cap in (2,4,8):
        now=time.perf_counter()
        vs,meta=value(a[0],a[1],m,cap,True)
        vt=value(t[0],t[1],m,cap)
        grad=np.zeros_like(a)
        for row in (0,1):
            for k in range(a.shape[1]):
                p=a.copy()
                p[row,k]+=1e-5
                hi=value(*p,m,cap)
                p[row,k]-=2e-5
                lo=value(*p,m,cap)
                grad[row,k]=np.clip(vs-vt,-1,1)*(hi-lo)/2e-5
        gradient=np.einsum("bi,bid->bd",grad,raw_jac)
        relative=float(np.linalg.norm(gradient-ref_raw)/max(np.linalg.norm(ref_raw),1e-30))
        cosine=float(np.vdot(gradient,ref_raw).real/max(np.linalg.norm(gradient)*np.linalg.norm(ref_raw),1e-30))
        rows.append(dict(cap=cap,student=vs,teacher=vt,rmse_two_kernels=float(np.sqrt(((vs-ref_s)**2+(vt-ref_t)**2)/2)),
                         raw_gradient_relative=relative,raw_gradient_cosine=cosine,elapsed_seconds=time.perf_counter()-now,**meta))
        if cap==8:
            assert abs(vs-ref_s)<1e-9 and abs(vt-ref_t)<1e-9 and relative<1e-3,(m["id"],relative,vs,ref_s)
    extra={}
    if m["edges"]=="star":
        sf=star(*a,m)
        assert abs(sf-ref_s)<1e-9
        extra=dict(star_leaf_elimination={"value":sf,"order":"sum leaves per fixed (teacher_hub,student_hub), then four hub assignments",
                                        "peak_local_matrix_elements":4})
    if m["readout"]!="fidelity":
        extra["observable_structural_support_by_reverse_block"]=cone(m,len(a[0])//2)
    return dict(cap_probes=rows,wall_seconds=time.perf_counter()-start,**extra)
