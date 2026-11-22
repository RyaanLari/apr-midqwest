"""Batched closed forms and four-parity transfer matrices for the written QRKD kernels."""
import torch
from torch import Tensor

from . import dense,mps

KernelSpec = mps.KernelSpec
BACKEND = "torch_analytic_path_v1"


def capabilities():
    return {"backend":BACKEND,"estimator":"deterministic analytic contraction",
            "specs":[("fidelity",1),("fidelity",2),("first_wire_hs",1)],
            "dtype":["torch.float32","torch.float64"],"precision":"input floating-point precision",
            "gradient":"native reverse-mode through trigonometric functions and batched transfer products",
            "tested_device_types":["cpu"],"truncation":None,"sampled":False,"shots":0}


def _two_block(a,b):
    """Construct one 4x4 old-/new-parity transfer per wire and ordered pair."""
    ah,bh=a/2,b/2
    bra=torch.stack((torch.cos(ah),torch.sin(ah)),-1)
    ket=torch.stack((torch.cos(bh),torch.sin(bh)),-1)
    c,s=torch.cos(bh-ah),torch.sin(bh-ah)
    rotation=torch.stack((c,-s,s,c),-1)
    parity=torch.arange(4,device=a.device)
    difference=parity[:,None] ^ parity[None,:]
    # Each old/new prefix parity bit pair recovers one bra/ket input bit via XOR.
    matrices=bra[...,difference>>1]*ket[...,difference&1]*rotation[...,None,:]
    # Balanced adjacent products preserve chronological order, including odd lengths.
    while matrices.shape[1]>1:
        length=matrices.shape[1]
        even=length-length%2
        products=matrices[:,:even:2] @ matrices[:,1:even:2]
        matrices=torch.cat((products,matrices[:,-1:]),dim=1) if length%2 else products
    overlap=matrices[:,0,0,:].sum(-1)
    return overlap.square()


def pair_values(features: Tensor,pairs: Tensor,kernel_spec: KernelSpec|dense.KernelSpec,
                execution_spec: str=BACKEND) -> dense.PairResult:
    """Return ordered live pair values; input semantics match the dense and MPS APIs."""
    if not isinstance(kernel_spec,(KernelSpec,dense.KernelSpec)) or execution_spec!=BACKEND:
        raise ValueError("Unsupported kernel or execution specification")
    n,r,measurement=kernel_spec.n_qubits,kernel_spec.repetitions,kernel_spec.measurement
    mps._check_features(features,n)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype!=torch.long or pairs.device!=features.device:
        raise ValueError("pairs must be a long [P,2] tensor on the feature device")
    if pairs.numel() and (pairs.min()<0 or pairs.max()>=len(features)):
        raise IndexError("Pair index outside the feature bank")
    distinct,inverse=torch.unique(pairs.reshape(-1),sorted=True,return_inverse=True)
    if len(pairs):
        with torch.autocast(device_type=features.device.type,enabled=False):
            grouped=features[distinct].reshape(len(distinct),features.shape[1]//n,n).sum(1)
            if not torch.isfinite(grouped).all():
                raise ValueError("Grouped features overflow input precision")
            left,right=inverse.reshape(len(pairs),2).unbind(1)
            if measurement=="first_wire_hs" and n>=2:
                # Nonnegative form of (1 + z_a z_b + x_a x_b)/2. Computing
                # 1 +/- sin(u)sin(v) through squares avoids near-antipodal cancellation.
                half=grouped[:,0]/2
                sine=torch.sin(grouped[:,1])
                cos2=torch.cos(grouped[:,1]).square()
                tail=cos2[left]+cos2[right]
                plus=(sine[left]+sine[right]).square()+tail
                minus=(sine[left]-sine[right]).square()+tail
                values=(plus*torch.cos(half[left]-half[right]).square()
                        +minus*torch.cos(half[left]+half[right]).square())/4
            elif r==1:
                half=grouped/2
                values=torch.cos(half[left]-half[right]).square().prod(-1)
            else:
                values=_two_block(grouped[left],grouped[right])
    else:
        values=features[:0,0]
    return dense.PairResult(values,{"backend":BACKEND,"estimator":"exact closed form or four-parity transfer",
           "dtype":str(features.dtype),"device":str(features.device),"bank_rows":len(features),
           "feature_width":features.shape[1],"encoded_distinct_rows":len(distinct),"pair_occurrences":len(pairs),
           "n_qubits":n,"repetitions":r,"measurement":measurement,"shots":0,
           "transfer_entries_before_reduction":16*n*len(pairs) if r==2 else 0,
           "truncation":None,"cost_scope":"logical initial transfer entries; excludes saved intermediates"})


def input_vjp(features: Tensor,pairs: Tensor,cotangents: Tensor,kernel_spec: KernelSpec|dense.KernelSpec,
              execution_spec: str=BACKEND) -> Tensor:
    if (cotangents.shape!=(len(pairs),) or cotangents.dtype!=features.dtype or
            cotangents.device!=features.device or not torch.isfinite(cotangents).all()):
        raise ValueError("cotangents must be finite [P] matching features dtype/device")
    with torch.inference_mode(False),torch.enable_grad():
        probe=features.detach().clone().requires_grad_(True)
        values=pair_values(probe,pairs,kernel_spec,execution_spec).values
        return torch.autograd.grad(values,probe,grad_outputs=cotangents.detach())[0]
