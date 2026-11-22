"""Shared registered classical and exact dense comparative relation objectives."""

import math

import torch
from torch.nn import functional as F

from . import baselines, dense


_DENSE = {"dense_fidelity_r1": (1, "fidelity"), "dense_fidelity_r2": (2, "fidelity"),
          "first_wire_hs_r1": (1, "first_wire_hs")}
_FIT = {"rbf", "random_features", "learned_relation", "feature_match"}


def prepare_rows(rows, scale=1.0):
    """Apply the common per-role intrinsic-width normalization before the slot multiplier."""
    return rows.float() * (scale / math.sqrt(rows.shape[1])) if rows.dtype != torch.float64 else (
        rows * (scale / math.sqrt(rows.shape[1])))


def _gamma(teacher):
    positive = torch.pdist(teacher).square()
    positive = positive[positive > 0]
    if not positive.numel():
        raise ValueError("Median positive teacher distance undefined on the registered fit bank")
    return math.log(2) / torch.quantile(positive, 0.5).item()


def _pca(rows, rank, *, whiten):
    center = rows.mean(0)
    centered = rows - center
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    retained = min(rank, len(singular))
    if retained != rank or singular[0] <= 0:
        raise ValueError("Registered PCA rank or positive leading fit spectrum unavailable")
    projection = vh[:rank].T
    if whiten:
        eigen = singular[:rank].square() / (len(rows) - 1)
        projection = projection / eigen.clamp_min(0.001 * eigen[0]).sqrt()
    return center, projection


def _rff(width, rank, gamma, seed):
    stream = torch.Generator().manual_seed(seed)
    weights = math.sqrt(2 * gamma) * torch.randn(width, rank, generator=stream, dtype=torch.float64)
    phases = 2 * math.pi * torch.rand(rank, generator=stream, dtype=torch.float64)
    return weights, phases


def _match(student, teacher, corpus, ridge):
    teacher_center = teacher.mean(0)
    student_center = student.mean(0)
    left, right = student - student_center, teacher - teacher_center
    if corpus == "mnist":
        u, _, vh = torch.linalg.svd(left.T @ right, full_matrices=False)
        projection = u @ vh
        target_projection = torch.eye(teacher.shape[1], dtype=teacher.dtype)
    else:
        _, target_projection = _pca(teacher, 64, whiten=False)
        eye = torch.eye(left.shape[1], dtype=left.dtype)
        projection = torch.linalg.solve(left.T @ left + ridge * eye, left.T @ right @ target_projection)
    return (student_center, projection), (teacher_center, target_projection)


def calibrate(family, student, teacher, losses, *, corpus):
    """Fit a transform once using only matched fit-only rows outside live optimization."""
    if family not in _FIT:
        return {}
    teacher = prepare_rows(teacher.detach().to(device="cpu", dtype=torch.float64))
    student = prepare_rows(student.detach().to(device="cpu", dtype=torch.float64))
    if student.shape[0] != teacher.shape[0]:
        raise ValueError("Calibration teacher/student rows have different identities")
    if family == "rbf":
        return {"gamma": _gamma(teacher)}
    if family == "random_features":
        gamma = _gamma(teacher)
        spec = losses[family]
        return {"gamma": gamma, "student": _rff(student.shape[1], spec["rank"], gamma, spec["seed"]),
                "teacher": _rff(teacher.shape[1], spec["rank"], gamma, spec["seed"])}
    if family == "learned_relation":
        rank = losses[family]["rank"]
        fixed_teacher_map = _pca(teacher, rank, whiten=True)
        fixed_student_map = fixed_teacher_map if corpus == "mnist" else _pca(student, rank, whiten=True)
        return {"student": fixed_student_map, "teacher": fixed_teacher_map}
    fixed_student_map, fixed_teacher_map = _match(student, teacher, corpus, losses["feature_match"]["calibration_ridge"])
    return {"student": fixed_student_map, "teacher": fixed_teacher_map}


def needs_fit(family):
    return family in _FIT


def fixed_transform(calibration, reference):
    """Transfer CUDA/CPU calibration tensors once before the learning loop."""
    return {key: tuple(t.to(device=reference.device, dtype=torch.float32) for t in value)
            if isinstance(value, tuple) else value for key, value in calibration.items()}


def _project(rows, transform):
    center, matrix = transform
    return (rows - center) @ matrix


def _values(rows, pairs, family, calibration, role, losses, qubits):
    if family in _DENSE:
        r, measurement = _DENSE[family]
        return dense.pair_values(rows, pairs, dense.KernelSpec(qubits, r, measurement)).values
    if family == "random_features":
        weights, phases = calibration[role]
        rows = math.sqrt(2 / weights.shape[1]) * torch.cos(rows @ weights + phases)
        spec = baselines.KernelSpec("linear")
    elif family == "learned_relation":
        rows = _project(rows, calibration[role])
        spec = baselines.KernelSpec("cosine")
    elif family == "rbf":
        spec = baselines.KernelSpec("rbf", gamma=calibration["gamma"])
    elif family == "polynomial":
        spec = baselines.KernelSpec("polynomial", gamma=losses["polynomial_gamma"],
                                    offset=losses["polynomial_offset"], degree=losses["polynomial_degree"])
    elif family == "trig_r1":
        spec = baselines.KernelSpec("trig_r1", n_qubits=qubits)
    else:
        spec = baselines.KernelSpec(family)
    return baselines.kernel_values(rows, pairs, spec)


def relation_term(student, teacher, student_pairs, teacher_pairs, trial, calibration, losses, qubits):
    """Keep teacher fixed and preserve live student gradients and pair multiplicity."""
    student = prepare_rows(student, trial.scale)
    teacher = prepare_rows(teacher.detach(), trial.scale)
    delta = losses["huber_delta"]
    if trial.family == "feature_match":
        actual = _project(student, calibration["student"])[student_pairs]
        expected = _project(teacher, calibration["teacher"])[teacher_pairs]
        return F.huber_loss(actual, expected, delta=delta)
    left = _values(student, student_pairs, trial.family, calibration, "student", losses, qubits)
    right = _values(teacher, teacher_pairs, trial.family, calibration, "teacher", losses, qubits)
    if torch.is_grad_enabled() and (not left.requires_grad or right.requires_grad):
        raise RuntimeError("Expected live student values and a detached teacher reference")
    return baselines.relation_loss(left, right, delta=delta)


def backend_identity_check(student, pairs, qubits):
    """Compare value and live, nonuniformly weighted input VJP for the identical R1 kernel."""
    rows = prepare_rows(student.detach().to(torch.float64)).requires_grad_()
    exact = dense.pair_values(rows, pairs, dense.KernelSpec(qubits)).values
    analytic = baselines.kernel_values(rows, pairs, baselines.KernelSpec("trig_r1", n_qubits=qubits))
    weights = torch.linspace(-0.7, 0.9, len(pairs), dtype=rows.dtype, device=rows.device)
    g_dense = torch.autograd.grad(exact @ weights, rows)[0]
    g_trig = torch.autograd.grad(analytic @ weights, rows)[0]
    value_error = (exact - analytic).abs().max().item()
    vjp_error = (g_dense - g_trig).abs().max().item()
    if not max(value_error, vjp_error) <= 1e-11:
        raise ArithmeticError("Dense and explicit classical R1 lie outside the registered identity tolerance")
    return {"max_abs_value_error": value_error, "max_abs_live_vjp_error": vjp_error,
            "tolerance": 1e-11, "ordered_pairs": len(pairs), "dtype": "float64"}
