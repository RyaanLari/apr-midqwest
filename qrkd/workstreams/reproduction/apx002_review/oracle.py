"""Independent APX-002 relation oracle: pure state and local density projectors; no producer backends."""
import math
import numpy as np
import torch


def values(features,pairs,kernel,truncated):
    a=features.reshape(len(features),-1,4).sum(1)
    c,s=torch.cos(a/2),torch.sin(a/2)
    v=torch.stack((c,s),-1)
    local=torch.stack((c,-s,s,c),-1).reshape(*a.shape,2,2)
    i,j=pairs.T
    if not truncated:
        # Wire zero is leftmost in explicit [q0,q1,q2,q3] tensor coordinates.
        state=torch.einsum("bi,bj,bk,bl->bijkl",*v.unbind(1))
        indices=torch.arange(16)
        for cut in range(3):
            control=(indices>>(3-cut))&1
            state=state.reshape(-1,16)[:,indices^(control<<(2-cut))]
        if kernel=="p1":
            q=state.reshape(-1,2,8)
            rho=q@q.mT
            return (rho[i]*rho[j]).sum((1,2))
        state=torch.einsum("bia,bjc,bkd,ble,bacde->bijkl",*local.unbind(1),state.reshape(-1,2,2,2,2))
        return (state[i].flatten(1)*state[j].flatten(1)).sum(1).square()
    # After each two-site CNOT, form both one-site marginals, project each onto
    # its isolated maximum eigenstate via a spectral polynomial, then re-factor.
    sites=list((v.unsqueeze(-1)*v.unsqueeze(-2)).unbind(1))
    ix=[0,1,3,2]
    eye=torch.eye(2,dtype=a.dtype)
    def dominant(r):
        gap=torch.sqrt((r[:,0,0]-r[:,1,1]).square()+4*r[:,0,1].square())
        trace=r.diagonal(dim1=-2,dim2=-1).sum(1)
        if torch.any(2*gap/(trace+gap)<=1e-10):
            raise ValueError("non-isolated local eigenspace")
        return .5*(eye+(2*r-trace[:,None,None]*eye)/gap[:,None,None])
    for cut in range(3):
        product=torch.einsum("bij,bkl->bikjl",sites[cut],sites[cut+1]).reshape(-1,4,4)
        after=product[:,ix][:,:,ix].reshape(-1,2,2,2,2)
        sites[cut]=dominant(torch.einsum("bikjk->bij",after))
        sites[cut+1]=dominant(torch.einsum("bikil->bkl",after))
    if kernel=="p1":
        r=sites[0]
        return (r[i]*r[j]).sum((1,2))
    evolved=local@torch.stack(sites,1)@local.mT
    return (evolved[i]*evolved[j]).sum((2,3)).prod(1)


def witness():
    # Source and partner reduce to a two-wire active suffix. Compute centered
    # differences with a separate NumPy SVD truncation on the two-wire state.
    def state(a,b,trunc):
        rot=lambda x:np.array([[math.cos(x/2),-math.sin(x/2)],[math.sin(x/2),math.cos(x/2)]])
        psi=np.kron(rot(a)[:,0],rot(b)[:,0])[[0,1,3,2]].reshape(2,2)
        if trunc:
            u,_,v=np.linalg.svd(psi,full_matrices=False)
            psi=np.outer(u[:,0],v[0])
        return (rot(a)@psi@rot(b).T).ravel()
    def kernel(a,truncate):
        return float((state(a,math.pi/4,truncate)@state(math.pi/4,math.pi/2,truncate))**2)
    target_derivatives=[.25*(1+1/math.sqrt(2)) + math.sqrt(2)/8,.25*(1+1/math.sqrt(2))]
    offset=sum(target_derivatives)/8
    output=[]
    for trunc,target in zip((False,True),target_derivatives):
        d=(kernel(1e-5,trunc)-kernel(-1e-5,trunc))/2e-5
        z=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        zero=z*0
        x=torch.stack([torch.stack([zero,zero,z,zero+math.pi/4]),
                       torch.stack([zero,zero,zero+math.pi/4,zero+math.pi/2])])
        k=values(x,torch.tensor([[0,1]]),"f2",trunc)[0]
        opt=torch.optim.Adam([z],lr=.001)
        obj=.5*k.square()+.5*(z-offset).square()
        obj.backward()
        gradient=float(z.grad)
        opt.step()
        assert abs(float(k.detach())-.25)<1e-12 and abs(d-target)<1e-8
        assert abs(gradient-(target/4-offset))<1e-12
        output.append({"K":float(k.detach()),"numpy_fd":d,"analytic":target,"objective_grad":gradient,"adam_step":float(z.detach())})
    assert output[0]["adam_step"]<0<output[1]["adam_step"]
    tie=torch.tensor([[math.pi/2,0,0,0],[.2,.3,.1,.1]],dtype=torch.float64)
    try:
        values(tie,torch.tensor([[0,1]]),"p1",True)
    except ValueError:
        return output
    raise AssertionError("Tied cutoff was accepted")
