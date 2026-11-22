"""Four-wire candidate, independent classical features and teacher-side label oracle."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_ext001 as registered

N = 4
DIM = 16


def normalize(raw):
    scales = np.sqrt(1 + np.mean(raw**2, axis=1, keepdims=True))
    return np.pi / 2 * np.tanh(raw / scales)


def local_density(states):
    return np.array([
        [registered.dense.reduced_density(state, q) for q in range(N)]
        for state in states
    ], dtype=complex).reshape(len(states), -1)


def registered_states(raw, method):
    return np.array([
        registered.state(registered.flat_angles(row, N), method) for row in raw
    ])


def teacher_features(raw, method):
    state = registered_states(raw, method)
    return state, local_density(state)


def teacher_labels(prepared, anchors, weights):
    state, local = prepared
    f = np.abs(state @ anchors[0].conj().T)**2
    h = (local @ anchors[1].conj().T).real / N
    return f @ weights["fidelity"], h @ weights["local"]


def site_matrices(a):
    angle_y = a[:N] / 2
    z_phase = np.exp(0.5j * a[N:])
    cos, sin = np.cos(angle_y), np.sin(angle_y)
    gates = np.empty((N, 2, 2), dtype=complex)
    gates[:, 0, 0] = z_phase.conj() * cos
    gates[:, 0, 1] = -z_phase.conj() * sin
    gates[:, 1, 0] = z_phase * sin
    gates[:, 1, 1] = z_phase * cos
    return gates


def cnot_chain():
    gate = np.eye(DIM)
    basis = np.arange(DIM)
    for target in range(1, N):
        control_bit = (basis >> (target - 1)) & 1
        gate = gate[basis ^ (control_bit << target)]
    return gate


CHAIN = cnot_chain()
IDENTITY = np.eye(2)
PAULI = [
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
]


def kron_all(gates):
    product = np.eye(1)
    for gate in reversed(gates):
        product = np.kron(product, gate)
    return product


PAULI_LOCAL = np.array([
    kron_all([p if i == q else IDENTITY for i in range(N)])
    for q in range(N) for p in PAULI
])


def classical_features(raw):
    angles = normalize(raw)
    vectors, sites = [], []
    for a in angles:
        gates = site_matrices(a)
        layer = CHAIN @ kron_all(gates)
        vectors.append(layer @ layer[:, 0])
        # With no entanglers each two-round output is an independent qubit.
        product_states = (gates @ gates)[:, :, 0]
        sites.append(np.einsum("qi,aij,qj->qa", product_states.conj(), PAULI, product_states).real)
    psi = np.array(vectors)
    density = psi[:, :, None] * psi[:, None, :].conj()
    rho = density.reshape(len(raw), -1)
    explicit_full = np.column_stack((rho.real, rho.imag))
    bloch = np.einsum("ni,aij,nj->na", psi.conj(), PAULI_LOCAL, psi, optimize=True).real
    explicit_local = np.column_stack((np.ones(len(raw)), bloch / np.sqrt(N))) / np.sqrt(2)
    return {"angles": angles, "SIM-F": explicit_full, "SIM-HS": explicit_local, "sites": np.array(sites)}


def public_features(raw, methods):
    # This constructor only sees public raw inputs. Teacher caches are inaccessible here.
    features = classical_features(raw)
    features["YY-F"] = registered_states(raw, methods["YY-F"])
    state, local = teacher_features(raw, methods["YZ-F"])
    features.update({"YZ-F": state, "YZ-HS": local})
    return features


def pairdist2(a, b):
    return np.maximum(np.sum(a*a, axis=1)[:, None] + np.sum(b*b, axis=1) - 2 * a @ b.T, 0)


def kernel(family, left, right, median):
    a, b = left["angles"], right["angles"]
    if family == "LINEAR":
        return a @ b.T / a.shape[1]
    if family == "POLY2":
        return (1 + a @ b.T / a.shape[1])**2
    if family.startswith("RBF-"):
        width = median * float(family.removeprefix("RBF-"))
        return np.exp(-pairdist2(a, b) / (2 * width**2))
    if family in ("SITE-F", "SITE-HS"):
        dot = np.einsum("nqc,mqc->nmq", left["sites"], right["sites"])
        overlaps = (1 + dot) / 2
        return np.prod(overlaps, axis=2) if family == "SITE-F" else np.mean(overlaps, axis=2)
    if family in ("YY-F", "YZ-F"):
        return np.abs(left[family] @ right[family].conj().T)**2
    if family == "YZ-HS":
        return (left[family] @ right[family].conj().T).real / N
    return left[family] @ right[family].T


def derivative_check(x, y, method):
    d = np.arange(1, 9, dtype=float)
    d /= np.linalg.norm(d)
    angles = registered.flat_angles(x, N)
    scale = np.sqrt(1 + np.mean(x**2))
    da = np.pi / 2 * (1 - np.tanh(x / scale)**2) * (
        d / scale - x * (x @ d) / (len(x) * scale**3)
    )
    other = registered.state(registered.flat_angles(y, N), method)
    raw = {}
    for readout, family in (("fidelity", "SIM-F"), ("hs1", "SIM-HS")):
        accumulated = 0.0
        for k, chain in enumerate(da):
            for r in range(method["reps"]):
                plus = registered.state(angles, method, (r, k, math.pi / 2))
                minus = registered.state(angles, method, (r, k, -math.pi / 2))
                derivative = (registered.kernel(plus, other, readout) -
                              registered.kernel(minus, other, readout)) / 2
                accumulated += chain * derivative
        step = 1e-5
        endpoints = classical_features(np.vstack((x + step*d, x - step*d, y)))[family]
        numerical = (endpoints[0] @ endpoints[2] - endpoints[1] @ endpoints[2]) / (2*step)
        assert abs(accumulated - numerical) < 2e-8
        raw[readout] = [accumulated, numerical]
    return raw
