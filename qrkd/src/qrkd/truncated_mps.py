"""Canonical truncated MPS for the real open-chain Ry/CNOT family.

The approximation truncates after each nearest-neighbor CNOT. It uses a
left-to-right orthogonality center during the staircase and normalizes
after each compression. Full-fidelity kernels omit the shared final
staircase. Approximate execution is CPU float64 and first-order only.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from . import dense, mps


BACKEND = "torch_mps_schmidt_truncated_v1"
EXACT_PATH = "structure_exact_v1"
STRESS_SPEC = "TN005-RY-DEPTH-STRESS-v1"


@dataclass(frozen=True)
class KernelSpec:
    """Written parent specifications plus clearly labeled fidelity depths 3–4."""

    n_qubits: int
    repetitions: int = 1
    measurement: str = "fidelity"

    def __post_init__(self):
        if type(self.n_qubits) is not int or self.n_qubits < 1:
            raise ValueError("n_qubits must be a positive integer")
        if type(self.repetitions) is not int or not (
            self.measurement == "fidelity" and 1 <= self.repetitions <= mps.MAX_DIAGNOSTIC_DEPTH
            or self.measurement == "first_wire_hs" and self.repetitions == 1
        ):
            raise ValueError("Unsupported measurement and repetition count")


@dataclass(frozen=True)
class TruncationSpec:
    max_bond: int
    gradient_policy: str = "spectral_vjp"
    min_relative_cutoff_gap: float = 1e-10
    min_relative_qr_sigma: float = 1e-10

    def __post_init__(self):
        if type(self.max_bond) is not int or self.max_bond < 1:
            raise ValueError("max_bond must be a positive integer")
        if self.gradient_policy not in {"spectral_vjp", "forward_only"}:
            raise ValueError("gradient_policy must be spectral_vjp or forward_only")
        for value in (self.min_relative_cutoff_gap, self.min_relative_qr_sigma):
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError("Relative conditioning guards must lie strictly between zero and one")


class UnsupportedTruncationGradient(RuntimeError):
    """The requested derivative crosses an ambiguous or poorly conditioned factorization."""

    def __init__(self, event):
        self.event = event
        super().__init__(
            f"{event['kind']} gradient unsupported at repetition {event['repetition']}, "
            f"cut {event['cut']}: {event['reason']}. Use forward_only or a larger exact bond budget."
        )


def capabilities():
    return {
        "backend": BACKEND,
        "execution_spec": "TruncationSpec",
        "verified_devices": ["cpu"],
        "approximate": True, "sampled": False, "noisy": False,
        "kernel_specs": ["fidelity r=1/2", "first_wire_hs r=1",
                         f"{STRESS_SPEC} fidelity r=3/4"],
        "dtypes": {"truncated": ["torch.float64"], "structure_exact": ["torch.float32", "torch.float64"]},
        "gradient": "first-order spectral-projector VJP through active truncation and guarded QR; "
                    "explicitly forward-only option; no surrogate gradient",
        "unsupported": "cutoff ties and near-guard gaps; ill-conditioned QR chart; higher-order approximate derivatives",
        "exact_policy": "dispatch structurally without numerical rank tests when budget covers the cut bound",
    }


class _RetainedProjector(torch.autograd.Function):
    """VJP of a real isolated left spectral subspace, independent of its basis."""

    @staticmethod
    def forward(ctx, matrix, basis, eigenvalues, rank):
        kept, dropped = basis[:, :rank], basis[:, rank:]
        gaps = eigenvalues[:rank][None, :] - eigenvalues[rank:][:, None]
        ctx.save_for_backward(matrix, kept, dropped, gaps)
        return kept @ kept.T

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        matrix, kept, dropped, gaps = ctx.saved_tensors
        cross = (dropped.T @ (gradient + gradient.T) @ kept) / gaps
        transfer = dropped @ cross @ kept.T
        return (transfer + transfer.T) @ matrix, None, None, None


def _pivots(basis):
    """Pick independent projector columns using detached rank-revealing pivots."""
    residual = basis.clone()
    selected = []
    for _ in range(basis.shape[1]):
        norms = torch.linalg.vector_norm(residual, dim=1)
        pivot = int(norms.argmax())
        selected.append(pivot)
        unit = residual[pivot] / norms[pivot]
        residual = residual - (residual @ unit)[:, None] * unit[None, :]
        residual[selected] = 0
    return selected


def _record(event, score, threshold, tracked, events, reason):
    event.update(relative_condition=score, guard_threshold=threshold, gradient_supported=score > threshold)
    events.append(event)
    if score <= threshold:
        event["reason"] = reason
        if tracked:
            raise UnsupportedTruncationGradient(event)


def _checked_qr(matrix, execution, event, tracked, events):
    singular = torch.linalg.svdvals(matrix.detach())
    score = float(singular[-1] / singular[0]) if singular[0] > 0 else 0.0
    _record({**event, "shape": list(matrix.shape)}, score, execution.min_relative_qr_sigma, tracked, events,
            "rank-deficient or poorly conditioned QR chart")
    return torch.linalg.qr(matrix, mode="reduced")


def _compress(matrix, execution, event, tracked, events):
    rank = execution.max_bond
    basis, singular, _ = torch.linalg.svd(matrix.detach(), full_matrices=True)
    eigenvalues = torch.nn.functional.pad(singular.square(), (0, matrix.shape[0] - len(singular)))
    relative_gap = float((eigenvalues[rank - 1] - eigenvalues[rank]) / eigenvalues[0])
    removed = float(eigenvalues[rank:].sum() / eigenvalues.sum())
    _record(
        {**event, "kind": "schmidt_cut", "shape": list(matrix.shape),
         "retained_bond": rank, "singular_values": singular.tolist(), "discarded_relative_weight": removed},
        relative_gap, execution.min_relative_cutoff_gap, tracked, events,
        "non-isolated or poorly conditioned retained Schmidt subspace",
    )
    retained = basis[:, :rank]
    projector = _RetainedProjector.apply(matrix, basis, eigenvalues, rank) if tracked else retained @ retained.T
    columns = _pivots(retained)
    left, _ = _checked_qr(projector[:, columns], execution, {**event, "kind": "projector_gauge"}, tracked, events)
    center = left.T @ matrix
    return left, center / torch.linalg.vector_norm(center)


def _start_center(sites, repetition, execution, tracked, events):
    """Sweep the center left, keeping right-orthonormal tensors."""
    for index in range(len(sites) - 1, 0, -1):
        left, _, right = sites[index].shape
        matrix = sites[index].reshape(left, 2 * right)
        if matrix.shape[1] <= left:
            transfer = matrix
            new_site = torch.eye(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
        else:
            orthogonal, triangular = _checked_qr(
                matrix.T, execution, {"kind": "right_gauge", "repetition": repetition, "cut": index - 1},
                tracked, events,
            )
            transfer, new_site = triangular.T, orthogonal.T
        sites[index] = new_site.reshape(new_site.shape[0], 2, right)
        sites[index - 1] = sites[index - 1] @ transfer


def _one_row(features, spec, execution, entangling_layers, tracked, events):
    n = spec.n_qubits
    angles = features.reshape(-1, n).sum(0)
    if not torch.isfinite(angles).all():
        raise ValueError("Grouped features overflow the supported angle precision")
    cosine, sine = torch.cos(angles / 2), torch.sin(angles / 2)
    sites = [torch.stack((cosine[q], sine[q])).reshape(1, 2, 1) for q in range(n)]
    for repetition in range(spec.repetitions):
        if repetition:
            sites = [
                mps._rotate(site[None], cosine[q:q + 1], sine[q:q + 1])[0]  # same written Ry convention
                for q, site in enumerate(sites)
            ]
        if repetition >= entangling_layers:
            continue
        if repetition:
            _start_center(sites, repetition, execution, tracked, events)
        for cut in range(n - 1):
            left, right = sites[cut:cut + 2]
            theta = torch.einsum("lsb,btr->lstr", left, right)
            theta = torch.stack((theta[:, 0], theta[:, 1].flip(1)), dim=1)
            matrix = theta.reshape(2 * left.shape[0], 2 * right.shape[-1])
            event = {"repetition": repetition, "cut": cut}
            if min(matrix.shape) > execution.max_bond:
                orthogonal, center = _compress(matrix, execution, event, tracked, events)
            elif matrix.shape[0] <= matrix.shape[1]:
                orthogonal = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
                center = matrix
            else:
                orthogonal, center = _checked_qr(
                    matrix, execution, {**event, "kind": "left_gauge"}, tracked, events,
                )
            bond = orthogonal.shape[1]
            sites[cut] = orthogonal.reshape(left.shape[0], 2, bond)
            sites[cut + 1] = center.reshape(bond, 2, right.shape[-1])
    return sites


def _measure(sites, inverse, spec):
    left, right = inverse.reshape(-1, 2).unbind(1)
    if spec.measurement == "fidelity":
        return mps._overlap(sites, left, right).square()
    density = mps._first_wire_density(sites)
    return (density[left] * density[right]).sum(dim=(1, 2))


def _evaluate(features, pairs, spec, execution, entangling_layers, exact, tracked):
    distinct, inverse = torch.unique(pairs.reshape(-1), sorted=True, return_inverse=True)
    sites, row_events = (), []
    if not pairs.numel():
        return features[:0, 0], sites, row_events, len(distinct)
    bank = features.index_select(0, distinct)
    if exact:
        sites = mps.encode_state(
            bank, spec.n_qubits, spec.repetitions, final_entangler=spec.measurement != "fidelity",
        )
    else:
        rows = []
        for bank_index, feature in zip(distinct.tolist(), bank.unbind(0)):
            events = []
            try:
                rows.append(_one_row(feature, spec, execution, entangling_layers, tracked, events))
            except UnsupportedTruncationGradient as error:
                raise UnsupportedTruncationGradient({**error.event, "bank_row": bank_index}) from error
            row_events.append({"bank_row": bank_index, "events": events})
        sites = tuple(torch.stack(column) for column in zip(*rows))
    return _measure(sites, inverse, spec), sites, row_events, len(distinct)


def pair_values(features: Tensor, pairs: Tensor, kernel_spec: KernelSpec | dense.KernelSpec | mps.KernelSpec,
                execution_spec: TruncationSpec) -> dense.PairResult:
    """Return ordered live values, or explicitly detached diagnostic values."""
    if not isinstance(kernel_spec, (KernelSpec, dense.KernelSpec, mps.KernelSpec)):
        raise ValueError("Provide a supported kernel specification")
    if not isinstance(execution_spec, TruncationSpec):
        raise ValueError("Provide a TruncationSpec")
    n, repetitions, measurement = kernel_spec.n_qubits, kernel_spec.repetitions, kernel_spec.measurement
    mps._check_features(features, n)
    if features.device.type != "cpu":
        raise ValueError("The TN-005 adapter supports CPU inputs")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long or pairs.device != features.device:
        raise ValueError("pairs must be a long [P,2] tensor on the features' device")
    if pairs.numel() and (pairs.min() < 0 or pairs.max() >= len(features)):
        raise IndexError("Pair index outside feature bank")

    entangling_layers = repetitions - (measurement == "fidelity")
    structural_bound = 2 ** min(entangling_layers, n // 2)
    exact = execution_spec.max_bond >= structural_bound
    if not exact and features.dtype != torch.float64:
        raise ValueError("Active Schmidt truncation requires CPU float64")
    live_policy = execution_spec.gradient_policy == "spectral_vjp"
    tracked = live_policy and features.requires_grad and torch.is_grad_enabled()
    passed = features if live_policy else features.detach()
    with torch.autocast(device_type="cpu", enabled=False):
        values, sites, row_events, distinct_count = _evaluate(
            passed, pairs, kernel_spec, execution_spec, entangling_layers, exact, tracked,
        )
    events = [event for row in row_events for event in row["events"]]
    truncated = [event for event in events if event["kind"] == "schmidt_cut"]
    return dense.PairResult(values, {
        "backend": BACKEND, "execution_path": EXACT_PATH if exact else "canonical_schmidt_truncation",
        "underlying_exact_backend": mps.BACKEND if exact else None,
        "stress_spec": STRESS_SPEC if repetitions > 2 else None,
        "measurement": measurement, "repetitions": repetitions, "n_qubits": n,
        "dtype": str(features.dtype), "device": str(features.device), "shots": 0,
        "bond_budget": execution_spec.max_bond, "structural_exact_bond_bound": structural_bound,
        "actual_internal_bonds": [site.shape[-1] for site in sites[:-1]],
        "pair_occurrences": len(pairs), "encoded_distinct_rows": distinct_count,
        "normalization": "unit norm initially; after each active truncation normalize the retained state",
        "gradient_policy": execution_spec.gradient_policy,
        "gradient_supported_at_input": live_policy and all(event["gradient_supported"] for event in events),
        "gradient_order": "first-order only" if not exact else "exact MPS operations",
        "discarded_relative_weights_are_local": True,
        "discarded_relative_weight_sum": sum(event["discarded_relative_weight"] for event in truncated),
        "factorization_events": row_events,
        "logical_final_site_bytes": sum(site.numel() * site.element_size() for site in sites),
        "largest_logged_factor_input_bytes": max(
            (math.prod(event["shape"]) * features.element_size() for event in events), default=0,
        ),
        "cost_scope": "logical final tensors and recorded factorization inputs; excludes saved graph and workspace",
    })


def input_vjp(features: Tensor, pairs: Tensor, cotangents: Tensor,
              kernel_spec: KernelSpec | dense.KernelSpec | mps.KernelSpec, execution_spec: TruncationSpec) -> Tensor:
    """Compute a first-order input VJP or raise an explicit unsupported error."""
    if not isinstance(execution_spec, TruncationSpec) or execution_spec.gradient_policy != "spectral_vjp":
        raise ValueError("input_vjp requires spectral_vjp mode")
    if (cotangents.shape != (len(pairs),) or cotangents.dtype != features.dtype
            or cotangents.device != features.device or not torch.isfinite(cotangents).all()):
        raise ValueError("cotangents must be finite [P] matching the feature dtype and device")
    with torch.inference_mode(False), torch.enable_grad():
        probe = features.detach().clone().requires_grad_(True)
        values = pair_values(probe, pairs, kernel_spec, execution_spec).values
        return torch.autograd.grad(values, probe, grad_outputs=cotangents.detach())[0]
