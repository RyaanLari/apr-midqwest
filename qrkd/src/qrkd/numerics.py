"""Small, dependency-free numerical oracles for QRKD investigations.

These are transparent correctness references, not performant production
simulators or a claim to reproduce the paper's training experiments.

Conventions are intentionally explicit:
* Qubit 0 is the least-significant bit of a state-vector index.
* Feature j is assigned to qubit j % n (interleaved angle encoding).
* Each local block applies R_y of the sum of that qubit's assigned features.
  This is algebraically equal to adjacent same-axis R_y gates.
* One entangling block applies CNOT(0, 1), then CNOT(1, 2), and so on.
* A repetition is a local block followed by that entangling block.

The explicit application order must be checked against a pinned paper/code
specification before a result is called a reproduction.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

State = tuple[complex, ...]
DensityMatrix = tuple[tuple[complex, complex], tuple[complex, complex]]
MAX_DENSE_QUBITS = 10


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number, not a boolean")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _width(n_qubits: int) -> int:
    n_qubits = _positive_int(n_qubits, "n_qubits")
    if n_qubits > MAX_DENSE_QUBITS:
        raise ValueError(
            f"Dense reference is limited to {MAX_DENSE_QUBITS} qubits; "
            "use a separately validated scalable backend for larger widths"
        )
    return n_qubits


def zero_state(n_qubits: int) -> State:
    """Return |0...0>, enforcing the reference simulator's width limit."""
    n_qubits = _width(n_qubits)
    return (1.0 + 0.0j,) + (0.0j,) * ((1 << n_qubits) - 1)


def state_width(state: Sequence[complex]) -> int:
    length = len(state)
    if length < 2 or length & (length - 1):
        raise ValueError("State length must be a power of two, at least two")
    width = length.bit_length() - 1
    _width(width)
    for amplitude in state:
        amplitude = complex(amplitude)
        if not (math.isfinite(amplitude.real) and math.isfinite(amplitude.imag)):
            raise ValueError("State amplitudes must be finite")
    return width


def norm_squared(state: Sequence[complex]) -> float:
    state_width(state)
    return math.fsum(abs(amplitude) ** 2 for amplitude in state)


def _normalized(state: Sequence[complex]) -> int:
    width = state_width(state)
    norm = norm_squared(state)
    if not math.isclose(norm, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"A normalized state is required; squared norm is {norm}")
    return width


def _qubit(qubit: int, width: int) -> int:
    if isinstance(qubit, bool) or not isinstance(qubit, int):
        raise ValueError("Qubit index must be an integer")
    if not 0 <= qubit < width:
        raise ValueError(f"Qubit {qubit} is outside [0, {width})")
    return qubit


def apply_ry(state: Sequence[complex], qubit: int, angle: float) -> State:
    """Apply R_y(angle) = [[cos(a/2), -sin(a/2)], [sin(a/2), cos(a/2)]]."""
    width = state_width(state)
    qubit = _qubit(qubit, width)
    angle = _finite_real(angle, "angle")
    cosine, sine = math.cos(angle / 2), math.sin(angle / 2)
    mask = 1 << qubit
    result = list(map(complex, state))
    for index in range(len(state)):
        if index & mask:
            continue
        other = index | mask
        a, b = complex(state[index]), complex(state[other])
        result[index] = cosine * a - sine * b
        result[other] = sine * a + cosine * b
    return tuple(result)


def apply_cnot(state: Sequence[complex], control: int, target: int) -> State:
    """Apply a CNOT as a basis permutation with the documented bit order."""
    width = state_width(state)
    control, target = _qubit(control, width), _qubit(target, width)
    if control == target:
        raise ValueError("CNOT control and target must differ")
    control_mask, target_mask = 1 << control, 1 << target
    result = [0.0j] * len(state)
    for index, amplitude in enumerate(state):
        destination = index ^ target_mask if index & control_mask else index
        result[destination] = complex(amplitude)
    return tuple(result)


def angle_sums(features: Sequence[float], n_qubits: int) -> tuple[float, ...]:
    """Sum interleaved features; require a whole number of encoding layers."""
    n_qubits = _positive_int(n_qubits, "n_qubits")
    if not features or len(features) % n_qubits:
        raise ValueError("Feature length must be positive and divisible by n_qubits")
    values = tuple(_finite_real(value, "feature") for value in features)
    return tuple(math.fsum(values[q::n_qubits]) for q in range(n_qubits))


def encode_state(
    features: Sequence[float],
    n_qubits: int,
    repetitions: int = 1,
    *,
    final_entangler: bool = True,
) -> State:
    """Evaluate the explicit [E R(features)]^r reference construction.

    Set final_entangler=False only to investigate cancellation of the final
    common unitary in a fidelity overlap. Earlier entanglers are retained.
    """
    n_qubits = _width(n_qubits)
    repetitions = _positive_int(repetitions, "repetitions")
    if not isinstance(final_entangler, bool):
        raise ValueError("final_entangler must be a boolean")
    angles = angle_sums(features, n_qubits)
    state = zero_state(n_qubits)
    for repetition in range(repetitions):
        for qubit, angle in enumerate(angles):
            state = apply_ry(state, qubit, angle)
        if final_entangler or repetition < repetitions - 1:
            for control in range(n_qubits - 1):
                state = apply_cnot(state, control, control + 1)
    return state


def inner_product(left: Sequence[complex], right: Sequence[complex]) -> complex:
    state_width(left)
    state_width(right)
    if len(left) != len(right):
        raise ValueError("Inner-product state dimensions must agree")
    terms = [complex(a).conjugate() * complex(b) for a, b in zip(left, right)]
    return complex(math.fsum(z.real for z in terms), math.fsum(z.imag for z in terms))


def fidelity(left: Sequence[complex], right: Sequence[complex]) -> float:
    """Squared pure-state overlap; unnormalized states are rejected."""
    _normalized(left)
    _normalized(right)
    return abs(inner_product(left, right)) ** 2


def fidelity_kernel(
    features_a: Sequence[float],
    features_b: Sequence[float],
    n_qubits: int,
    repetitions: int = 1,
) -> float:
    return fidelity(
        encode_state(features_a, n_qubits, repetitions),
        encode_state(features_b, n_qubits, repetitions),
    )


def r1_analytic_kernel(
    features_a: Sequence[float], features_b: Sequence[float], n_qubits: int
) -> float:
    """Closed form for ONE repetition; never substitute this for r >= 2."""
    angles_a = angle_sums(features_a, n_qubits)
    angles_b = angle_sums(features_b, n_qubits)
    return math.prod(
        math.cos((a - b) / 2) ** 2 for a, b in zip(angles_a, angles_b)
    )


def reduced_density(state: Sequence[complex], qubit: int = 0) -> DensityMatrix:
    """Trace out all qubits except the specified one."""
    width = _normalized(state)
    qubit = _qubit(qubit, width)
    mask = 1 << qubit
    diagonal_0: list[float] = []
    diagonal_1: list[float] = []
    off_diagonal: list[complex] = []
    for index in range(len(state)):
        if index & mask:
            continue
        a, b = complex(state[index]), complex(state[index | mask])
        diagonal_0.append(abs(a) ** 2)
        diagonal_1.append(abs(b) ** 2)
        off_diagonal.append(a * b.conjugate())
    rho01 = complex(
        math.fsum(z.real for z in off_diagonal),
        math.fsum(z.imag for z in off_diagonal),
    )
    return (
        (complex(math.fsum(diagonal_0)), rho01),
        (rho01.conjugate(), complex(math.fsum(diagonal_1))),
    )


def density_overlap(left: DensityMatrix, right: DensityMatrix) -> float:
    """Tr(left right), intended for the one-qubit reduced states above.

    The self-overlap is purity. It is not forced to one as a pure-state
    fidelity diagonal would be. Inputs are checked for shape and Hermiticity.
    """
    for rho in (left, right):
        if len(rho) != 2 or any(len(row) != 2 for row in rho):
            raise ValueError("Expected a 2 by 2 matrix")
        values = [complex(value) for row in rho for value in row]
        if not all(math.isfinite(z.real) and math.isfinite(z.imag) for z in values):
            raise ValueError("Density matrix entries must be finite")
        if any(abs(complex(rho[i][i]).imag) > 1e-9 for i in range(2)):
            raise ValueError("Density matrix must be Hermitian")
        if abs(complex(rho[0][1]) - complex(rho[1][0]).conjugate()) > 1e-9:
            raise ValueError("Density matrix must be Hermitian")
    overlap = sum(left[i][j] * right[j][i] for i in range(2) for j in range(2))
    if abs(overlap.imag) > 1e-9:
        raise ArithmeticError("Density overlap unexpectedly has an imaginary part")
    return overlap.real


def purity(rho: DensityMatrix) -> float:
    return density_overlap(rho, rho)


def projected_kernel(
    features_a: Sequence[float],
    features_b: Sequence[float],
    n_qubits: int,
    repetitions: int = 1,
    *,
    qubit: int = 0,
) -> float:
    """Example projected kernel Tr[rho_q(a) rho_q(b)], not all PQK families."""
    return density_overlap(
        reduced_density(encode_state(features_a, n_qubits, repetitions), qubit),
        reduced_density(encode_state(features_b, n_qubits, repetitions), qubit),
    )


def directional_derivative(
    function: Callable[[Sequence[float]], float],
    point: Sequence[float],
    direction: Sequence[float],
    *,
    step: float = 1e-6,
) -> float:
    """Central finite-difference derivative in the supplied, unscaled direction.

    This is a diagnostic reference. It does not provide a differentiable
    production training backend or guarantee that a detached loss is live.
    """
    if not point or len(point) != len(direction):
        raise ValueError("Point and direction must have the same positive dimension")
    step = _finite_real(step, "step")
    if step <= 0:
        raise ValueError("step must be positive")
    point = tuple(_finite_real(x, "point coordinate") for x in point)
    direction = tuple(_finite_real(x, "direction coordinate") for x in direction)
    plus = [x + step * d for x, d in zip(point, direction)]
    minus = [x - step * d for x, d in zip(point, direction)]
    upper, lower = float(function(plus)), float(function(minus))
    if not (math.isfinite(upper) and math.isfinite(lower)):
        raise ArithmeticError("Function returned a nonfinite value")
    return (upper - lower) / (2 * step)


def input_gradient(
    function: Callable[[Sequence[float]], float],
    point: Sequence[float],
    *,
    step: float = 1e-6,
) -> tuple[float, ...]:
    """Finite-difference gradient for small reference problems only."""
    if not point:
        raise ValueError("Point must have positive dimension")
    return tuple(
        directional_derivative(
            function,
            point,
            [1.0 if i == j else 0.0 for i in range(len(point))],
            step=step,
        )
        for j in range(len(point))
    )
