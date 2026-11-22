"""Independent state amplitudes, rank singularities and projected MPS derivatives."""
import hashlib
import json
import math
import os
import subprocess
import sys
import types
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
REF="9255c1463852001e3b01e147fbcf0b6851d7ec4f"
pkg = types.ModuleType("reviewmps")
pkg.__path__ = []
sys.modules[pkg.__name__] = pkg
for name in ("numerics","dense","mps"):
    subject = types.ModuleType(pkg.__name__ + "." + name)
    sys.modules[subject.__name__] = subject
    blob = subprocess.check_output(["git","show",REF + ":src/qrkd/" + name + ".py"])
    exec(compile(blob,name+".py","exec"),subject.__dict__)
    setattr(pkg,name,subject)
mps=pkg.mps


def sparse(n, active, rounds, keep=True):
    # Array bits are physically reversed relative to the producer tensor order.
    amplitudes = {0: 1.0}
    for layer in range(rounds):
        for q, theta in active:
            c,s = np.cos(theta/2),np.sin(theta/2)
            nxt = {}
            for word,u in amplitudes.items():
                bit = (word >> q) & 1
                nxt[word] = nxt.get(word,0) + c*u
                flip = word ^ (1 << q)
                nxt[flip] = nxt.get(flip,0) + (s if bit==0 else -s)*u
            amplitudes = nxt
        if keep or layer+1 < rounds:
            nxt = {}
            for word, val in amplitudes.items():
                for q in range(n-1):
                    if (word >> q)&1:
                        word ^= 2 << q
                nxt[word] = val
            amplitudes = nxt
    return amplitudes


def contract_path(sites, word):
    left=torch.ones((1,),dtype=sites[0].dtype)
    for q,site in enumerate(sites):
        left=left @ site[0,:,(word>>q)&1,:]
    return left[0]


def states_and_tangents():
    max_state=max_tangent=0.
    records=[]
    # Zero, maximally entangled repeated singular values, near-null and generic.
    for n,r,theta,other in [(5,1,0.,0.),(5,1,np.pi/2,0.),(6,2,1e-10,0.61),
                             (6,3,0.37,-0.41),(7,4,-0.26,0.34),(97,1,np.pi/2,0.),
                             (97,2,0.21,-0.31),(97,4,0.51,0.)]:
        for keep in (False, True):
            q2 = n//2
            x=torch.zeros((1,n),dtype=torch.float64)
            x[0,0],x[0,q2]=theta,other
            x.requires_grad_(True)
            sites=mps.encode_state(x,n,r,final_entangler=keep)
            lim = r if keep else r-1
            bonds=[a.shape[-1] for a in sites[:-1]]
            assert all(chi<=min(1<<min(i, n-i),1<<lim) for i,chi in enumerate(bonds,1))
            active=[(0,theta),(q2,other)]
            ref=sparse(n,active,r,keep)
            # For narrow examples compare every basis word. At width 97,
            # project onto the full analytically known support plus an absent word.
            words=list(range(1<<n)) if n<20 else sorted(set(ref)|{(1<<(n-2))+1})
            stacked=torch.stack([contract_path(sites,w) for w in words])
            truth=np.array([ref.get(w,0.) for w in words])
            state_err=float(np.max(abs(stacked.detach().numpy()-truth)))
            max_state=max(max_state,state_err)
            assert abs(float(truth@truth)-1) < 1e-12
            coeff=np.array([((w%41)-20)/21 for w in words])
            objective=torch.dot(stacked,torch.from_numpy(coeff))
            grad=torch.autograd.grad(objective,x)[0]
            for i,q in enumerate([0,q2]):
                marked=active.copy()
                marked[i]=(q,active[i][1]+1e-25j)
                shifted=sparse(n,marked,r,keep)
                tangent=sum(c*shifted.get(w,0).imag for c,w in zip(coeff,words))/1e-25
                max_tangent=max(max_tangent,abs(float(grad[0,q])-tangent))
            ranks = []
            if n<20:
                # Reference amplitudes use LSB-first physical positions.
                mat=truth.reshape((2,)*n).transpose(tuple(reversed(range(n))))
                ranks=[int(np.linalg.matrix_rank(mat.reshape(1<<cut,-1),tol=1e-12)) for cut in range(1,n)]
                assert all(rank<=bond for rank,bond in zip(ranks,bonds))
            records.append({"n":n,"r":r,"keep_suffix":keep,"max_bond":max(bonds),"rank":max(ranks) if ranks else None})
    assert max_state<3e-12 and max_tangent<3e-12
    return {"cases":records,"max_amplitude_error":max_state,"max_state_tangent_error":max_tangent}


def projection():
    rng=np.random.default_rng(532)
    pairs=[(0,0),(0,2),(1,3),(2,1),(0,2),(3,3)]
    cot=np.array([0.27,1.35,-0.9,0.63,-0.36,-0.42])
    p=torch.tensor(pairs,dtype=torch.long)
    max_val=max_grad=0.
    for n in (2,3,19,65):
        raw=rng.normal(0,0.31,(5,2*n))
        raw[0]=0
        raw[1]=0
        raw[1,0]=np.pi/2
        raw[3,0]=raw[1,0]+1e-10
        v=raw.reshape(5,2,n).sum(1)
        grad=np.zeros_like(v)
        targets=[]
        # For r=1 the single-wire reduced Bloch vector is
        # (sin(a0)*sin(a1),0,cos(a0)). Deeper target wires cancel on tracing.
        for k,(i,j) in enumerate(pairs):
            x,y=v[i],v[j]
            def local(a):
                return np.array([np.sin(a[0])*np.sin(a[1]),np.cos(a[0])])
            a,b=local(x),local(y)
            targets.append((1+a@b)/2)
            for row,angles,opposite in [(i,x,b),(j,y,a)]:
                grad[row,0]+=cot[k]*np.array([np.cos(angles[0])*np.sin(angles[1]),-np.sin(angles[0])])@opposite/2
                grad[row,1]+=cot[k]*np.cos(angles[1])*np.sin(angles[0])*opposite[0]/2
        x=torch.tensor(raw,dtype=torch.float64,requires_grad=True)
        spec=mps.KernelSpec(n,1,"first_wire_hs")
        out=mps.pair_values(x,p,spec)
        live=torch.autograd.grad(torch.dot(out.values,torch.from_numpy(cot)),x)[0]
        max_val=max(max_val,float(np.max(abs(out.values.detach().numpy()-targets))))
        max_grad=max(max_grad,float(np.max(abs(live.numpy()-np.tile(grad,(1,2))))))
    assert max_val<3e-12 and max_grad<3e-12
    return {"n":[2,3,19,65],"max_value_error":max_val,"max_vjp_error":max_grad}


print(json.dumps({"producer":REF,"mps_sha256":hashlib.sha256(blob).hexdigest(),
                  "state":states_and_tangents(),"projection":projection()},indent=2))
