"""Independent complex transfer, explicit raw pullback and little-endian dense reference."""
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

EPS = 1e-12
NATIVE = np.array([[0, 1], [1, 2], [0, 1], [2, 3]], dtype=np.int64)


def split(raw):
    rows = np.asarray(raw, dtype=np.float64)
    bins = rows.reshape(len(rows), 32, -1).mean(-1)
    norm = np.linalg.norm(bins, axis=1, keepdims=True)
    z = bins / np.maximum(norm, EPS)
    a, b = (z.reshape(-1, 4, 8)[:, :, start:start+4].sum(1) for start in (0, 4))
    np.testing.assert_allclose(a+b, z.reshape(-1,8,4).sum(1), atol=1e-15, rtol=1e-14)
    def pull(da, db):
        dz = np.tile(np.concatenate((da, db), axis=1), (1, 4))
        radial = z * np.sum(z * dz, axis=1, keepdims=True)
        dy = (dz - np.where(norm >= EPS, radial, 0.0)) / np.maximum(norm, EPS)
        width = rows.shape[1] // 32
        return np.repeat(dy / width, width, axis=1)
    return a, b, pull


def overlap(au, bu, av, bv, chain=True):
    """Compute complex <u|v> and all four vectors of angle derivatives of its fidelity."""
    n = len(au)
    phase_sign = np.array([-.5, .5])
    bit = np.array([[0, 1], [1, 0]]) if chain else np.array([[0, 1], [0, 1]])
    ts, dts = [], []
    for i in range(n):
        u = np.array([np.cos(au[i]/2), np.sin(au[i]/2)])
        v = np.array([np.cos(av[i]/2), np.sin(av[i]/2)])
        du = np.array([-u[1],u[0]])/2
        dv = np.array([-v[1],v[0]])/2
        phase = np.exp(1j * (bv[i]-bu[i]) * phase_sign)
        matrix = (u*v)[bit] * phase
        ts.append(matrix)
        dts.append(((du*v)[bit]*phase, -1j*phase_sign*matrix,
                    (u*dv)[bit]*phase, 1j*phase_sign*matrix))
    forward = [np.array([1.+0j,0j])]
    for m in ts:
        forward.append(forward[-1] @ m)
    backward = np.ones(2,dtype=complex)
    amplitude = forward[-1].sum()
    jac = np.zeros((4,n))
    for i in range(n-1,-1,-1):
        jac[:,i] = [2*(np.conj(amplitude) * (forward[i] @ dm @ backward)).real for dm in dts[i]]
        backward = ts[i] @ backward
    return amplitude, jac


def score_grad(raw, edges, method):
    a,b,pull = split(raw)
    values, adj = [], []
    for i,j in edges:
        if method == "original":
            d=(a[i]+b[i])-(a[j]+b[j])
            cs = np.cos(d/2)**2
            v = float(np.prod(cs))
            dx = np.array([-.5*np.sin(d[q])*np.prod(np.delete(cs,q)) for q in range(4)])
            jac = np.stack((dx,dx,-dx,-dx))
        else:
            amp,jac = overlap(a[i],b[i],a[j],b[j],method=="candidate")
            v = float(abs(amp)**2)
        values.append(v)
        adj.append(jac)
    def vjp(cot):
        da, db = np.zeros_like(a), np.zeros_like(b)
        for (i,j), d, c in zip(edges, adj, cot, strict=True):
            da[i]+=c*d[0]
            db[i]+=c*d[1]
            da[j]+=c*d[2]
            db[j]+=c*d[3]
        return pull(da,db)
    return np.array(values), vjp


def separable(a,b,c,d):
    return np.prod(np.cos(a/2)*np.cos(c/2)*np.exp(-.5j*(d-b))+
                   np.sin(a/2)*np.sin(c/2)*np.exp(.5j*(d-b)))


def dense_angles(a,b,chain=True):
    """Apply gates to an explicit little-endian state using rotations of selected bit groups."""
    n = a.shape[1]
    size = 1<<n
    ids = torch.arange(size)
    state = torch.zeros((len(a),size),dtype=a.dtype)
    state[:,0] = 1
    for q in range(n):
        flipped = ids^(1<<q)
        # A real R_y sends amplitudes to (c*v0 - s*v1, s*v0 + c*v1).
        sign = torch.where((ids&(1<<q))==0,-1.,1.).to(a.dtype)
        state = a[:,q:q+1].mul(.5).cos()*state + a[:,q:q+1].mul(.5).sin()*state[:,flipped]*sign
    if chain:
        for q in range(n-1):
            permutation = torch.where((ids & (1<<q))!=0, ids^(1<<(q+1)), ids)
            state=state[:,permutation]
    phases = torch.zeros_like(state)
    for q in range(n):
        signs = torch.where((ids & (1<<q))!=0,.5,-.5).to(a.dtype)
        phases = phases + b[:,q:q+1]*signs
    return torch.complex(state*phases.cos(),state*phases.sin())


def dense(raw,edges,method):
    bins = raw.reshape(len(raw),32,-1).mean(-1)
    z = torch.nn.functional.normalize(bins,p=2,dim=1,eps=EPS)
    a,b = [torch.stack([sum(z[:,8*j+k+q] for j in range(4)) for q in range(4)],1) for k in (0,4)]
    if method=="original":
        a,b=a+b,torch.zeros_like(b)
    st=dense_angles(a,b,method!="no_cnot")
    u,v=edges.T
    amp=(st[u].conj()*st[v]).sum(1)
    return amp.real.square()+amp.imag.square()
