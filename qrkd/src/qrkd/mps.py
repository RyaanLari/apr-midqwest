"""Exact differentiable open-chain MPS for the specified Ry/CNOT encodings.

A site has axes [batch, left bond, physical bit, right bond]. Site zero is
the first (most-significant) bit of an explicitly expanded coefficient tensor.
All internal contractions use the input floating-point precision.
"""
from dataclasses import dataclass

import torch
from torch import Tensor

from . import dense


BACKEND = "torch_mps_exact_v1"
FULL_BACKEND = "torch_mps_full_exact_v1"
_SUPPORTED = (("fidelity", 1), ("fidelity", 2), ("first_wire_hs", 1))
MAX_DIAGNOSTIC_DEPTH = 4


@dataclass(frozen=True)
class KernelSpec:
    """Same named mathematical choices as dense.KernelSpec, including widths above ten."""
    n_qubits: int
    repetitions: int = 1
    measurement: str = "fidelity"

    def __post_init__(self):
        if type(self.n_qubits) is not int or self.n_qubits < 1:
            raise ValueError("n_qubits must be a positive integer")
        if type(self.repetitions) is not int or (self.measurement,self.repetitions) not in _SUPPORTED:
            raise ValueError("Unsupported kernel measurement and repetition count")


def capabilities():
    return {"backend": BACKEND, "executions": [BACKEND, FULL_BACKEND],
            "estimator": "exact real open-boundary matrix product state",
            "specs": [{"measurement": m,"repetitions":r} for m,r in _SUPPORTED],
            "n_qubits": "positive integer with D a positive multiple of n; limited by host memory",
            "dtypes": ["torch.float32","torch.float64"], "verified_device_types": ["cpu"],
            "gradient": "live Torch reverse mode on linear and bilinear tensor operations",
            "basis": "physical order 0 through n-1; qubit zero first in expansion",
            "encoding": "zero product input, interleaved Ry sums, chronological ascending CNOT",
            "state_only_max_repetitions": MAX_DIAGNOSTIC_DEPTH, "truncation": None,
            "approximate": False, "sampled": False, "noisy": False}


def _check_features(features, n):
    if type(n) is not int or n < 1:
        raise ValueError("n_qubits must be a positive integer")
    if features.ndim != 2 or features.dtype not in (torch.float32,torch.float64):
        raise ValueError("Expected float32/float64 features [N,D]")
    if not features.shape[1] or features.shape[1] % n:
        raise ValueError("The positive feature width must be divisible by n_qubits")
    if not torch.isfinite(features).all():
        raise ValueError("Feature coordinates must be finite")


def _rotate(site, c, s):
    up, down = site.unbind(2)
    c, s = c[:,None,None], s[:,None,None]
    return torch.stack((c*up-s*down,s*up+c*down),dim=2)


def _staircase(sites):
    # Open a two-valued bond for P0 (x) I + P1 (x) X on each edge.
    for i in range(len(sites)-1):
        control, target = sites[i], sites[i+1]
        up, down = control.unbind(2)
        zero = torch.zeros_like(up)
        p0 = torch.stack((up,zero),dim=2)
        p1 = torch.stack((zero,down),dim=2)
        sites[i] = torch.cat((p0,p1),dim=3)
        sites[i+1] = torch.cat((target,target.flip((2,))),dim=1)


def _trim_physical_dimensions(sites):
    """Exact identity factorizations cap boundary bonds by physical dimension.

    If a left block has fewer rows than outgoing columns, write M = I M and
    absorb M into the next tensor. The right sweep uses M = M I. Decisions
    depend only on shapes, with no numerical rank test or discarded entries.
    """
    for i in range(len(sites)-1):
        a, b = sites[i:i+2]
        batch, left, _, bond = a.shape
        if 2*left < bond:
            dim = 2*left
            sites[i] = torch.eye(dim,dtype=a.dtype,device=a.device).reshape(1,left,2,dim).expand(batch,-1,-1,-1)
            sites[i+1] = torch.bmm(a.flatten(1,2),b.flatten(2)).reshape(batch,dim,2,b.shape[-1])
    for i in range(len(sites)-1,0,-1):
        a, b = sites[i-1:i+1]
        batch, bond, _, right = b.shape
        if 2*right < bond:
            dim = 2*right
            sites[i] = torch.eye(dim,dtype=b.dtype,device=b.device).reshape(1,dim,2,right).expand(batch,-1,-1,-1)
            sites[i-1] = torch.bmm(a.flatten(1,2),b.flatten(2)).reshape(batch,a.shape[1],2,dim)


def _encode_checked(features, n, repetitions, final_entangler):
    count, width = features.shape
    angles = features.reshape(count,width//n,n).sum(1)
    if not torch.isfinite(angles).all():
        raise ValueError("Grouped features overflow the supported angle precision")
    c, s = torch.cos(angles/2), torch.sin(angles/2)
    local = torch.stack((c,s),dim=-1)
    sites = [local[:,q,None,:,None] for q in range(n)]
    for layer in range(repetitions):
        if layer:
            sites = [_rotate(a,c[:,q],s[:,q]) for q,a in enumerate(sites)]
        if final_entangler or layer < repetitions-1:
            _staircase(sites)
            _trim_physical_dimensions(sites)
    return tuple(sites)


def encode_state(features: Tensor, n_qubits: int, repetitions: int = 1,
                 *, final_entangler: bool = True) -> tuple[Tensor, ...]:
    """Return actual full or pre-suffix tensors. Depths 3–4 are diagnostic extensions."""
    _check_features(features,n_qubits)
    if type(repetitions) is not int or not 1 <= repetitions <= MAX_DIAGNOSTIC_DEPTH:
        raise ValueError("Diagnostic state supports one to four repetitions")
    if type(final_entangler) is not bool:
        raise ValueError("final_entangler must be boolean")
    with torch.autocast(device_type=features.device.type,enabled=False):
        return _encode_checked(features,n_qubits,repetitions,final_entangler)


def _overlap(sites, left_indices, right_indices):
    env = sites[0].new_ones((len(left_indices),1,1))
    for site in sites:
        left, right = site[left_indices], site[right_indices]
        # E' = sum_s A_s.T E B_s, without materializing the transfer matrix.
        up = left[:,:,0,:].transpose(1,2) @ (env @ right[:,:,0,:])
        down = left[:,:,1,:].transpose(1,2) @ (env @ right[:,:,1,:])
        env = up + down
    return env[:,0,0]


def _first_wire_density(sites):
    env = sites[0].new_ones((len(sites[0]),1,1))
    for site in reversed(sites[1:]):
        up, down = site.unbind(2)
        env = (up @ env) @ up.transpose(1,2) + (down @ env) @ down.transpose(1,2)
    front = sites[0][:,0,:,:]
    return (front @ env) @ front.transpose(1,2)


def pair_values(features: Tensor, pairs: Tensor, kernel_spec: KernelSpec | dense.KernelSpec,
                execution_spec: str = BACKEND) -> dense.PairResult:
    """Exact ordered scalar values. Default strips a common final E only for full fidelity."""
    if not isinstance(kernel_spec,(KernelSpec,dense.KernelSpec)) or execution_spec not in (BACKEND,FULL_BACKEND):
        raise ValueError("Unsupported kernel or MPS execution specification")
    n, r, measurement = kernel_spec.n_qubits, kernel_spec.repetitions, kernel_spec.measurement
    _check_features(features,n)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype!=torch.long or pairs.device!=features.device:
        raise ValueError("pairs must be a long [P,2] tensor on the features' device")
    if pairs.numel() and (pairs.min()<0 or pairs.max()>=len(features)):
        raise IndexError("Pair index outside feature bank")
    distinct, inverse = torch.unique(pairs.reshape(-1),sorted=True,return_inverse=True)
    keep = execution_spec==FULL_BACKEND or measurement!="fidelity"
    sites = ()
    if len(pairs):
        with torch.autocast(device_type=features.device.type,enabled=False):
            sites = _encode_checked(features.index_select(0,distinct),n,r,keep)
            left,right = inverse.reshape(len(pairs),2).unbind(1)
            if measurement=="fidelity":
                values = _overlap(sites,left,right).square()
            else:
                rho = _first_wire_density(sites)
                values = (rho[left]*rho[right]).sum((1,2))
    else:
        values = features[:0,0]
    shapes = [tuple(s.shape[1:]) for s in sites]
    return dense.PairResult(values, {
        "backend":execution_spec,"measurement":measurement,"n_qubits":n,"repetitions":r,
        "dtype":str(features.dtype),"device":str(features.device),"estimator":"exact MPS",
        "truncation":None,"discarded_weight":0.0,"svd_in_backward":False,
        "bank_rows":len(features),"encoded_distinct_rows":len(distinct),"feature_width":features.shape[1],
        "pair_occurrences":len(pairs),"final_entangler_retained":keep,"actual_site_shapes_lpr":shapes,
        "allocated_internal_bonds":[shape[2] for shape in shapes[:-1]],"shots":0,
        "site_tensor_logical_bytes":sum(s.numel()*s.element_size() for s in sites),
        "cost_scope":"allocated bond shapes and logical site array sizes; views, scratch and saved backward storage differ"})


def input_vjp(features: Tensor, pairs: Tensor, cotangents: Tensor,
              kernel_spec: KernelSpec | dense.KernelSpec, execution_spec: str = BACKEND) -> Tensor:
    """Isolated diagnostic VJP. Training uses pair_values(...).values directly."""
    if (cotangents.shape != (len(pairs),) or cotangents.dtype != features.dtype or
            cotangents.device != features.device or not torch.isfinite(cotangents).all()):
        raise ValueError("cotangents must be finite [P] matching features dtype/device")
    with torch.inference_mode(False), torch.enable_grad():
        probe = features.detach().clone().requires_grad_(True)
        values = pair_values(probe,pairs,kernel_spec,execution_spec).values
        return torch.autograd.grad(values,probe,grad_outputs=cotangents.detach())[0]
