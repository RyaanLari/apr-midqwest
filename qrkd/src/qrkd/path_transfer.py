"""Two-block Ry/path-CNOT fidelity and tangent from a four-state parity sum."""
from __future__ import annotations

from math import cos, fsum, isfinite, sin
from typing import Sequence


def _half_rotation(angle: float, tangent: float):
    """The two amplitudes Ry(angle)|0> and their directional derivatives."""
    c, s = cos(angle / 2), sin(angle / 2)
    return (c, s), (-s * tangent / 2, c * tangent / 2)


def two_block_fidelity(
    angles_a: Sequence[float],
    angles_b: Sequence[float],
    direction_a: Sequence[float],
    direction_b: Sequence[float],
) -> tuple[float, float]:
    """Return global fidelity and its two-endpoint directional derivative.

    Each input is one summed rotation angle (or tangent) per wire. The two
    blocks reuse these angles. The open staircase is ordered 0→1, 1→2, … .
    The four weights at a cut distinguish the bra and ket prefix parities.
    Work grows linearly with the number of wires, with constant working space.
    No normalized or truncated intermediate state enters this recurrence.
    """
    n = len(angles_a)
    if not n or any(len(vector) != n for vector in (angles_b, direction_a, direction_b)):
        raise ValueError("Supply two angle vectors and two directions of equal positive length")
    weights = [1.0, 0.0, 0.0, 0.0]
    tangents = [0.0] * 4
    parities = ((0, 0), (0, 1), (1, 0), (1, 1))
    for a, b, da, db in zip(angles_a, angles_b, direction_a, direction_b):
        if not all(isfinite(x) for x in (a, b, da, db)):
            raise ValueError("Angles and directions must be finite")
        bra, dbra = _half_rotation(a, da)
        ket, dket = _half_rotation(b, db)
        # Ry(a)^T Ry(b) is the local rotation between the two first-block states.
        (c, s), (dc, ds) = _half_rotation(b - a, db - da)
        central, dcentral = (c, -s, s, c), (dc, -ds, ds, dc)
        next_weights, next_tangents = [], []
        for idx, (i, j) in enumerate(parities):
            amplitude = tangent = 0.0
            for prev, (u, v) in enumerate(parities):
                # Recover the two input bits before the cumulative XOR.
                x, y = i ^ u, j ^ v
                local = bra[x] * ket[y]
                dlocal = dbra[x] * ket[y] + bra[x] * dket[y]
                amplitude += weights[prev] * local
                tangent += tangents[prev] * local + weights[prev] * dlocal
            next_weights.append(amplitude * central[idx])
            next_tangents.append(tangent * central[idx] + amplitude * dcentral[idx])
        weights, tangents = next_weights, next_tangents
    overlap = fsum(weights)
    return overlap * overlap, 2 * overlap * fsum(tangents)
