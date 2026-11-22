"""Differentiable dense reference for the written local Ry / open CNOT staircase.

Qubit zero is the most significant basis bit. Feature j rotates wire j % n.
The first local layer forms a product state. Further layers reuse the same angles.
Every staircase applies chronological CNOT(0,1), CNOT(1,2), ... once per edge.
Both pair operands come from one supplied bank. The caller resolves row identity.
"""
from dataclasses import dataclass

import torch
from torch import Tensor

from .numerics import MAX_DENSE_QUBITS


BACKEND = "torch_dense_exact_v1"
_SUPPORTED = (("fidelity", 1), ("fidelity", 2), ("first_wire_hs", 1))
_DTYPES = (torch.float32, torch.float64)


@dataclass(frozen=True)
class KernelSpec:
    n_qubits: int
    repetitions: int = 1
    measurement: str = "fidelity"

    def __post_init__(self):
        if type(self.n_qubits) is not int or not 1 <= self.n_qubits <= MAX_DENSE_QUBITS:
            raise ValueError(f"n_qubits must be an integer between 1 and {MAX_DENSE_QUBITS}")
        if type(self.repetitions) is not int or (self.measurement, self.repetitions) not in _SUPPORTED:
            raise ValueError(f"Unsupported measurement and repetition count: {self.measurement}, {self.repetitions}")


@dataclass(frozen=True)
class PairResult:
    values: Tensor
    metadata: dict


def capabilities() -> dict:
    """Execution limits and mathematical identity, independent of a particular batch."""
    return {"backend": BACKEND, "estimator": "exact dense real statevector",
            "specs": [{"measurement": m, "repetitions": r} for m, r in _SUPPORTED],
            "n_qubits_range": [1, MAX_DENSE_QUBITS], "input": "finite [N,D], positive D divisible by n",
            "dtypes": [str(dt) for dt in _DTYPES], "verified_device_types": ["cpu"],
            "gradient": "live Torch reverse-mode autograd; isolated diagnostic input_vjp",
            "encoding": "all zero, interleaved Ry sums in radians, ascending control->next CNOT",
            "basis": "qubit 0 is the most significant bit", "approximate": False,
            "sampled": False, "noisy": False, "truncation": None}


def _validate(features, pairs, spec, execution_spec):
    if not isinstance(spec, KernelSpec) or execution_spec != BACKEND:
        raise ValueError("Provide a dense.KernelSpec and the supported execution backend")
    if features.ndim != 2 or features.dtype not in _DTYPES:
        raise ValueError("features must be a float32 or float64 matrix [N,D]")
    if not features.shape[1] or features.shape[1] % spec.n_qubits:
        raise ValueError("The positive feature width must be divisible by n_qubits")
    if not torch.isfinite(features).all():
        raise ValueError("Feature coordinates must be finite")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long or pairs.device != features.device:
        raise ValueError("pairs must be a [P,2] long tensor on the feature device")
    if pairs.numel() and (pairs.min() < 0 or pairs.max() >= features.shape[0]):
        raise IndexError("A pair index is outside the feature bank")


def _states(features, spec):
    count, width = features.shape
    n = spec.n_qubits
    angles = features.reshape(count, width // n, n).sum(1)
    if not torch.isfinite(angles).all():
        raise ValueError("Grouped features overflow the supported angle precision")
    cosine, sine = torch.cos(angles / 2), torch.sin(angles / 2)
    local = torch.stack((cosine, sine), dim=-1)
    state = local[:, 0, :]
    for q in range(1, n):
        state = (state[:, :, None] * local[:, None, q, :]).flatten(1)

    # Ascending CNOTs replace bits by prefix XORs. Gather with the inverse
    # permutation x = y XOR (y >> 1), interpreted in most-significant-bit order.
    destination = torch.arange(1 << n, device=features.device)
    source = destination ^ (destination >> 1)
    for block in range(spec.repetitions):
        if block:
            for q in range(n):
                low, high = state.reshape(count, 1 << q, 2, 1 << (n-q-1)).unbind(2)
                c, s = cosine[:,q,None,None], sine[:,q,None,None]
                state = torch.stack((c*low-s*high, s*low+c*high), dim=2).flatten(1)
        if n > 1:
            state = state.index_select(1, source)
    return state


def pair_values(features: Tensor, pairs: Tensor, kernel_spec: KernelSpec,
                execution_spec: str = BACKEND) -> PairResult:
    """Return live [P] values and structural counts. Preserve repeats, self-pairs and order."""
    _validate(features, pairs, kernel_spec, execution_spec)
    n, r = kernel_spec.n_qubits, kernel_spec.repetitions
    distinct, inverse = torch.unique(pairs.reshape(-1), sorted=True, return_inverse=True)
    rows, count = distinct.numel(), len(pairs)
    if count == 0:
        values = features[:0, 0]
    else:
        states = _states(features.index_select(0, distinct), kernel_spec)
        left, right = inverse.reshape(count, 2).unbind(1)
        if kernel_spec.measurement == "fidelity":
            values = (states[left] * states[right]).sum(-1).square()
        else:
            amplitudes = states.reshape(rows, 2, 1 << (n-1))
            low, high = amplitudes.unbind(1)
            off_diagonal = (low * high).sum(-1)
            # Explicit contractions preserve the supplied dtype under Torch autocast.
            densities = torch.stack((low.square().sum(-1), off_diagonal, off_diagonal,
                                     high.square().sum(-1)), dim=1)
            values = (densities[left] * densities[right]).sum(1)
    return PairResult(values, {
        "backend": BACKEND, "estimator": "exact dense real statevector", "dtype": str(features.dtype),
        "device": str(features.device), "n_qubits": n, "repetitions": r, "measurement": kernel_spec.measurement,
        "bank_rows": len(features), "feature_width": features.shape[1],
        "pair_occurrences": count, "encoded_distinct_rows": rows,
        "one_final_state_batch_bytes": rows*(1 << n)*features.element_size(),
        "angle_sum_additions": rows*(features.shape[1]-n),
        "logical_grouped_ry_gates": rows*n*r, "logical_cnot_gates": rows*(n-1)*r,
        "batch_staircase_permutations": r if rows and n > 1 else 0,
        "terms_per_pair_dot": (1 << n) if kernel_spec.measurement == "fidelity" else 4,
        "shots": 0, "cost_scope": "structural forward counts; state bytes exclude temporaries and autograd"})


def input_vjp(features: Tensor, pairs: Tensor, cotangents: Tensor, kernel_spec: KernelSpec,
              execution_spec: str = BACKEND) -> Tensor:
    """An isolated first-order input VJP, leaving caller tensors and .grad untouched.

    Training through a network should use pair_values(...).values directly.
    """
    if (cotangents.shape != (pairs.shape[0],) or cotangents.dtype != features.dtype
            or cotangents.device != features.device or not torch.isfinite(cotangents).all()):
        raise ValueError("cotangents must be a finite [P] tensor matching feature dtype and device")
    with torch.inference_mode(False), torch.enable_grad():
        probe = features.detach().clone().requires_grad_(True)
        result = pair_values(probe, pairs, kernel_spec, execution_spec)
        return torch.autograd.grad(result.values, probe, grad_outputs=cotangents.detach())[0]
