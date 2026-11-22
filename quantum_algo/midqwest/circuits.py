"""Differentiable, noiseless statevector circuits; wire 0 is the least significant bit.

Rotations use exp(-i theta P / 2). No external quantum SDK is required.
"""
import torch


def zero_state(batch_shape, qubits, device=None, dtype=torch.complex64):
    state = torch.zeros(*batch_shape, 1 << qubits, device=device, dtype=dtype)
    state[..., 0] = 1
    return state


def rotate(state, theta, target, axis, control=None):
    """Apply a batched RY or (controlled) RX without constructing a dense unitary."""
    indices = torch.arange(state.shape[-1], device=state.device)
    bit = ((indices >> target) & 1).to(state.real.dtype)
    partner = state[..., indices ^ (1 << target)]
    c, s = torch.cos(theta[..., None] / 2), torch.sin(theta[..., None] / 2)
    if axis == "y":
        result = c * state + s * (2 * bit - 1) * partner
    elif axis == "x":
        result = c * state - 1j * s * partner
    else:
        raise ValueError("Only x and y rotation axes are supported")
    if control is not None:
        if target == control:
            raise ValueError("Control and target must differ")
        result = torch.where(((indices >> control) & 1).bool(), result, state)
    return result


def ansatz_spec(qubits, layers=1):
    """Ansatz 14: two RY banks and two directed rings of CRX per layer."""
    if qubits < 2 or layers < 1:
        raise ValueError("At least two qubits and one layer are required")
    gates = []
    for _ in range(layers):
        gates.extend(("y", q, None) for q in range(qubits))
        gates.extend(("x", (q + 1) % qubits, q) for q in reversed(range(qubits)))
        gates.extend(("y", q, None) for q in range(qubits))
        gates.extend(("x", (q - 1) % qubits, q) for q in [qubits - 1, *range(qubits - 1)])
    return gates


def ansatz(state, angles, qubits, layers=1):
    gates = ansatz_spec(qubits, layers)
    if angles.shape[-1] != len(gates):
        raise ValueError(f"Expected {len(gates)} circuit angles")
    for k, (axis, target, control) in enumerate(gates):
        state = rotate(state, angles[..., k], target, axis, control)
    return state


def lcu(state, angles, coefficients, qubits, layers):
    expanded = state.unsqueeze(-2).expand(*angles.shape[:-1], state.shape[-1])
    evolved = ansatz(expanded, angles, qubits, layers)
    return (evolved * coefficients[..., None]).sum(dim=-2)


def polynomial_mix(state, angles, weights, polynomial, qubits, layers):
    """Reference-style p(M)|0>, with L1-normalized complex LCU and polynomial.

    This is an effective operator simulation, NOT a synthesis of QSVT phases.
    For general nonnormal M, p(M) is not a singular-value polynomial transform.
    """
    eps = torch.finfo(state.real.dtype).eps
    weights = weights / weights.abs().sum().clamp_min(eps)
    coefficients = polynomial / polynomial.abs().sum().clamp_min(eps)
    power = state
    result = coefficients[0] * power
    for coefficient in coefficients[1:]:
        power = lcu(power, angles, weights, qubits, layers)
        result = result + coefficient * power
    return result


def postselect(state):
    probability = state.abs().square().sum(dim=-1)
    # An exactly zero success probability has no conditional output state.
    if bool((probability < 1e-20).any()):
        raise FloatingPointError("Postselection probability is numerically zero")
    return state / probability.sqrt()[..., None], probability


def expectations(state, qubits):
    """Return X0..Xq, Y0..Yq, Z0..Zq expectation values."""
    indices = torch.arange(state.shape[-1], device=state.device)
    x, y, z = [], [], []
    for q in range(qubits):
        sign = 1 - 2 * ((indices >> q) & 1)
        partner = state[..., indices ^ (1 << q)]
        overlap = state.conj() * partner
        x.append(overlap.sum(-1).real)
        y.append((overlap * (-1j * sign)).sum(-1).real)
        z.append((state.abs().square() * sign).sum(-1))
    return torch.stack(x + y + z, dim=-1)
