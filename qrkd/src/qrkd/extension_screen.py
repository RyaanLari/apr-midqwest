"""Exact differentiable maps for the finite EXT-001-R1 registry."""
import math

import torch


def angles(raw, n, layout):
    if raw.ndim == 4:
        _, _, h, w = raw.shape
        cols = n//2
        if h < 2 or w < cols:
            raise ValueError("Grid cannot support the registered tiles")
        tiles = [raw[:, :, r*h//2:(r+1)*h//2, c*w//cols:(c+1)*w//cols].flatten(1)
                 for r in range(2) for c in range(cols)]
        a = torch.stack([t.mean(1) for t in tiles], 1)
        b = torch.stack([(t.square().mean(1)+1e-8).sqrt() for t in tiles], 1)
    elif raw.ndim == 2 and raw.shape[1] >= 2*n and layout == "row_major":
        width = raw.shape[1]
        u = torch.stack([raw[:, k*width//(2*n):(k+1)*width//(2*n)].mean(1)
                         for k in range(2*n)],1)
        a,b = u.chunk(2,dim=1)
    else:
        raise ValueError("Unsupported raw view")
    order = {"row_major":list(range(n)), "snake":[0,1,3,2], "permuted":[0,3,1,2]}[layout]
    if len(order) != n:
        raise ValueError("Unsupported layout/width")
    u = torch.cat((a[:,order],b[:,order]),1)
    return math.pi/2 * torch.tanh(u/(1+u.square().mean(1,keepdim=True)).sqrt())


def single(a,b,axes):
    c,s = torch.cos(a/2),torch.sin(a/2)
    if axes == "YY":
        c,s = torch.cos((a+b)/2),torch.sin((a+b)/2)
        return torch.stack((c,-s,s,c),-1).reshape(*c.shape,2,2).to(torch.complex128)
    phase = torch.exp(0.5j*b)
    return torch.stack((phase.conj()*c,-phase.conj()*s,phase*s,phase*c),-1).reshape(*c.shape,2,2)


def local(state,q,matrix):
    batch = state.shape[0]
    v = state.reshape(batch,-1,2,2**q)
    return torch.einsum("bij,bljr->blir",matrix.expand(batch,2,2),v).reshape(batch,-1)


def states(a,method,shift=None):
    batch,width = a.shape
    n = width//2
    state = torch.zeros(batch,2**n,dtype=torch.complex128,device=a.device)
    state[:,0] = 1
    index = torch.arange(2**n,device=a.device)
    perms = [index ^ (((index >> (q-1 if method["edges"]=="open" else 0)) & 1) << q)
             for q in range(1,n)]
    for r in range(method["reps"]):
        z = a
        if shift is not None and shift[0] == r:
            delta = torch.zeros_like(a)
            delta[:,shift[1]] = shift[2]
            z = a+delta
        gates = single(*z.chunk(2,dim=1),method["axes"])
        for q in range(n):
            state = local(state,q,gates[:,q])
        for perm in perms:
            state = state[:,perm]
    return state


def observations(s):
    n = s.shape[1].bit_length()-1
    index = torch.arange(2**n)
    z = torch.stack([1-2*((index>>q)&1) for q in range(n)],1).to(s.real)
    probability = s.abs().square()
    xy = []
    for q in range(n):
        idx = index[((index>>q)&1)==0]
        product = (s[:,idx].conj()*s[:,idx+(1<<q)]).sum(1)
        xy.append(torch.stack((2*product.real,2*product.imag),1))
    xy = torch.stack(xy,1)
    return torch.cat((xy[:,:,0],xy[:,:,1],probability@z,probability@(z[:,:-1]*z[:,1:])),1)


def observable_kernel(l,r,n,kind):
    dot = l[:,:3*n] @ r[:,:3*n].T
    hs = (1+dot/n)/2
    if kind == "hs1":
        return hs
    return (hs+(1+l[:,3*n:] @ r[:,3*n:].T/(n-1))/2)/2


def encode(a,m):
    s = states(a,m)
    return s if m["readout"]=="fidelity" else observations(s)


def kernel(l,r,m,n):
    if m["readout"]=="fidelity":
        return (l.conj() @ r.T).abs().square()
    return observable_kernel(l,r,n,m["readout"])


def classical(a,b,m,kind,bandwidth):
    n = a.shape[1]//2
    if kind == "RBF":
        return torch.exp(-torch.cdist(a,b).square()/(2*bandwidth**2))
    if kind == "COS2":
        def norm(z):
            return torch.nn.functional.normalize(z,dim=1,eps=1e-15)
        return (norm(a) @ norm(b).T).square()
    if kind == "EDGE-TRIG":
        def features(z):
            az,bz = z.chunk(2,1)
            f = torch.stack((az.sin(),az.cos(),bz.sin(),bz.cos()),-1)
            edge = f[:,:-1,:,None]*f[:,1:,None,:]
            return torch.nn.functional.normalize(torch.cat((f.flatten(1),edge.flatten(1)),1),dim=1)
        return features(a) @ features(b).T
    if kind != "TRIG-SITE":
        raise ValueError(kind)
    def sites(z):
        U = single(*z.chunk(2,1),m["axes"])
        sites = torch.linalg.matrix_power(U,m["reps"])[...,0]
        d = sites[:,:,0].conj()*sites[:,:,1]
        zz = sites[:,:,0].abs().square()-sites[:,:,1].abs().square()
        return torch.cat((2*d.real,2*d.imag,zz,zz[:,:-1]*zz[:,1:]),1)
    left,right = sites(a),sites(b)
    if m["readout"]!="fidelity":
        return observable_kernel(left,right,n,m["readout"])
    dot = (left[:,:3*n].reshape(-1,3,n)[:,None]*right[:,:3*n].reshape(-1,3,n)[None,:]).sum(2)
    return ((1+dot)/2).prod(2)


def basis_probs(s):
    n = s.shape[1].bit_length()-1
    c = 1/math.sqrt(2)
    hx = s.new_tensor([[c,c],[c,-c]])
    hy = s.new_tensor([[c,-1j*c],[c,1j*c]])
    probs = []
    for basis in (hx,hy,None):
        v = s
        if basis is not None:
            for q in range(n):
                v = local(v,q,basis[None])
        probs.append(v.abs().square())
    return torch.stack(probs,1)


def shot_features_table(n):
    index = torch.arange(2**n)
    z = torch.stack([1-2*((index>>q)&1) for q in range(n)],1)
    return torch.cat((z,z[:,:-1]*z[:,1:]),1)
