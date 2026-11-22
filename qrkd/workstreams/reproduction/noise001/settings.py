"""Construct per-gate shifts and estimate pairwise residual/VJP from measurement probabilities."""
from itertools import combinations
import math
import numpy as np

from qrkd.device_noise import N,METHODS,flat_slots,simulate

BITS=(np.arange(2**N)[:,None] >> np.arange(N)) & 1
Z=1-2*BITS
ZZ=Z[:,:-1]*Z[:,1:]
WEIGHTS=np.r_[np.full(3*N,1/(4*N)),np.full(N-1,1/(4*(N-1)))]


class SettingBank:
    def __init__(self,method,compilations):
        self.method=method
        self.compilations=compilations
        self.return_test=METHODS[method][-1]=="return"
        self.cache={}
        self.tags={}
        self.rows=[]

    def distribution(self,values,basis):
        key=(basis,values.tobytes())
        if key not in self.cache:
            self.cache[key]=simulate(self.compilations[basis],values)
        return self.cache[key]

    def register(self,tag,values,basis):
        self.tags[(*tag,basis)]=len(self.rows)
        self.rows.append(self.distribution(values,basis))

    def populate(self,student,teacher):
        a=np.stack([flat_slots(row,self.method)[0] for row in student])
        b=np.stack([flat_slots(row,self.method)[0] for row in teacher])
        self.jac=np.stack([flat_slots(row,self.method)[1] for row in student])
        self.G=a.shape[1]
        if self.return_test:
            for kind,arr in (("base",a),("teacher",b)):
                self.register((kind,),arr.flatten(),"return")
            for i in range(2):
                for k in range(self.G):
                    for sign in (1,-1):
                        val=a.copy()
                        val[i,k]+=sign*math.pi/2
                        self.register(("shift",i,k,sign),val.flatten(),"return")
        else:
            for i in range(2):
                for basis in ("X","Y","Z"):
                    for kind,arr in (("base",a),("partner",a),("teacher",b)):
                        self.register((kind,i),arr[i],basis)
                    for k in range(self.G):
                        for sign in (1,-1):
                            v=a[i].copy()
                            v[k]+=sign*math.pi/2
                            self.register(("shift",i,k,sign),v,basis)
        return self

    def probabilities(self,condition):
        return np.stack([row[condition] for row in self.rows])

    def statistics(self,probs,errors):
        # probs is [replicate, independent setting, logical bitstring].
        attenuation=1-2*errors
        if self.return_test:
            inv=np.where(BITS[None,:,:],-errors[:,None,:],1-errors[:,None,:])/attenuation[:,None,:]
            witness=inv.prod(axis=2)
            p0=np.einsum("rsk,rk->rs",probs,witness)
            lookup=lambda *tag:p0[:,self.tags[(*tag,"return")]]
            measured,target=lookup("base"),lookup("teacher")
            deriv=np.stack([np.stack([.5*(lookup("shift",i,k,1)-lookup("shift",i,k,-1))
                                               for k in range(self.G)],axis=-1) for i in range(2)],axis=1)
        else:
            def obs(*tag):
                vals=[probs[:,self.tags[(*tag,axis)],:] for axis in ("X","Y","Z")]
                pauli=[v @ Z / attenuation for v in vals]
                zz=vals[-1] @ ZZ /(attenuation[:,:-1]*attenuation[:,1:])
                return np.concatenate([*pauli,zz],axis=1)
            def kernel(left,right):
                return .5+np.sum(left*WEIGHTS*right,axis=1)
            measured=kernel(obs("base",0),obs("base",1))
            target=kernel(obs("teacher",0),obs("teacher",1))
            deriv=[]
            for i in range(2):
                partner=obs("partner",1-i)
                grad=[np.sum(.5*(obs("shift",i,k,1)-obs("shift",i,k,-1))*WEIGHTS*partner,axis=1)
                      for k in range(self.G)]
                deriv.append(np.stack(grad,axis=1))
            deriv=np.stack(deriv,axis=1)
        residual=measured-target
        slope=np.clip(residual,-1,1)
        grad=slope[:,None,None]*np.einsum("rag,agj->raj",deriv,self.jac)
        return measured,target,grad

    def pair(self,rows,condition):
        a=[flat_slots(x,self.method)[0] for x in rows]
        if self.return_test:
            return self.distribution(np.concatenate(a),"return")[condition][0]
        def features(v):
            p=[self.distribution(v,b)[condition] for b in ("X","Y","Z")]
            return np.r_[p[0]@Z,p[1]@Z,p[2]@Z,p[2]@ZZ]
        l,r=map(features,a)
        return .5+np.sum(l*WEIGHTS*r)


def oracle(student,teacher,method):
    import torch
    from qrkd import dense,extension_screen as ext
    from pathlib import Path
    import json
    s=torch.tensor(student,dtype=torch.float64,requires_grad=True)
    t=torch.tensor(teacher,dtype=torch.float64)
    pairs=list(combinations(range(4),2))
    def calc(raw):
        if method.startswith("S0"):
            return dense.pair_values(raw,torch.tensor(pairs),dense.KernelSpec(N,METHODS[method][0])).values
        root=Path(__file__).resolve().parents[3]
        registry=json.loads((root/"research/specifications/extensions/EXT-001-R1.json").read_bytes())
        m=next(x for x in registry["methods"] if x["id"]==method)
        features=ext.encode(ext.angles(raw,N,"row_major"),m)
        full=ext.kernel(features,features,m,N)
        return torch.stack([full[i,j] for i,j in pairs])
    sv,tv=calc(s),calc(t)
    loss=torch.nn.functional.smooth_l1_loss(sv[0],tv[0])
    grad=torch.autograd.grad(loss,s)[0][:2]
    return sv.detach().numpy(),tv.detach().numpy(),grad.detach().numpy()


def summaries(value,truth):
    err=value-truth
    return {"mean":float(np.mean(value)),"bias":float(np.mean(err)),"rmse":float(np.sqrt(np.mean(err**2))),
            "empirical_025_975":np.quantile(value,[.025,.975]).tolist()}


def grad_summary(values,truth):
    err=np.linalg.norm((values-truth).reshape(len(values),-1),axis=1)
    denom=np.linalg.norm(truth)
    return {"mean_gradient_bias_l2":float(np.linalg.norm(values.mean(0)-truth)),
            "mean_gradient_error_l2":float(err.mean()),"relative_rms_l2":float(np.sqrt((err**2).mean())/denom),
            "error_l2_empirical_025_975":np.quantile(err,[.025,.975]).tolist()}
