"""Independent, two-qubit float64 Schmidt truncation and finite-difference checks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ZERO = np.array([1., 0., 0., 0.])
CNOT = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.], [0., 0., 1., 0.]])
STEPS = (1e-4, 1e-5, 1e-6)


def rotation(angle):
    c, s = math.cos(angle/2), math.sin(angle/2)
    return np.array([[c, -s], [s, c]])


def state(a, b, cap):
    full = CNOT @ (np.kron(rotation(a), rotation(b)) @ ZERO)
    matrix = full.reshape(2, 2)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    compressed = ((u[:, :cap] * s[:cap]) @ vh[:cap]).reshape(4)
    return compressed / np.linalg.norm(compressed), s


def kernel(angles, reference, cap):
    x, _ = state(*angles, cap)
    y, _ = state(*reference, cap)
    return float(abs(np.vdot(x, y))**2)


def central(fn, x, h):
    return (fn(x+h) - fn(x-h))/(2*h)


def close(actual, expected, tol):
    if not math.isclose(actual, expected, abs_tol=tol, rel_tol=0):
        raise AssertionError(f"{actual} versus {expected}, tolerance {tol}")


def smooth(fn, t, value, derivative):
    actual = fn(t)
    close(actual, value, 1e-12)
    finite = [central(fn, t, h) for h in STEPS]
    for d in finite:
        close(d, derivative, 1e-8)
    return {"value": actual, "analytic_derivative": derivative, "central_derivatives": finite}


def run():
    plus = (math.pi/2, math.pi/2)
    zero = (0., 0.)
    smooth_rows = []
    for t in (-1e-6, 0., 1e-6, .3):
        full_value = (1+math.sin(t))/4
        full_slope = math.cos(t)/4
        _, singular = state(t, 0., 1)
        row = {"theta": t, "schmidt_values": singular.tolist(), "discarded_weight": float(singular[1]**2)}
        close(row["discarded_weight"], math.sin(t/2)**2, 1e-15)
        for cap in (1, 2):
            row[f"cap{cap}"] = smooth(lambda a: kernel((a, 0.), plus, cap), t,
                                      .25 if cap == 1 else full_value, 0. if cap == 1 else full_slope)
        row["absolute_value_error"] = abs(row["cap2"]["value"]-row["cap1"]["value"])
        row["absolute_derivative_error"] = abs(full_slope)
        smooth_rows.append(row)

    crossing = []
    for offset in (1e-2, 1e-4, 1e-6):
        left, right = math.pi/2-offset, math.pi/2+offset
        row = {"offset": offset}
        for cap in (1, 2):
            fn = lambda a: kernel((a, 0.), zero, cap)
            lo, hi = fn(left), fn(right)
            close(lo, 1. if cap == 1 else math.cos(left/2)**2, 1e-12)
            close(hi, 0. if cap == 1 else math.cos(right/2)**2, 1e-12)
            # Remain on the same side of the nondifferentiable point.
            h = offset/10
            lo_d, hi_d = central(fn, left, h), central(fn, right, h)
            tol = h*h/12 + 2e-8
            close(lo_d, 0. if cap == 1 else -math.sin(left)/2, tol)
            close(hi_d, 0. if cap == 1 else -math.sin(right)/2, tol)
            row[f"cap{cap}"] = {"left": lo, "right": hi, "left_derivative": lo_d, "right_derivative": hi_d,
                                "derivative_step": h, "quotient_across_tie": (hi-lo)/(2*offset)}
        crossing.append(row)

    positive = {f"cap{cap}": smooth(lambda a: kernel((0., a), zero, cap), math.pi/3, .75, -math.sqrt(3)/4)
                for cap in (1, 2)}
    optimizer = {}
    for cap in (1, 2):
        loss = lambda a: kernel((a, 0.), plus, cap)**2/2
        d = central(loss, 0., 1e-5)
        next_t = -.1*d
        close(next_t, 0. if cap == 1 else -.00625, 1e-10)
        optimizer[f"cap{cap}"] = {"initial": 0., "loss": loss(0.), "loss_derivative": d, "next_theta": next_t}
    return {"numpy": np.__version__, "dtype": "float64", "smooth_fd_steps": STEPS, "missing_tangent": smooth_rows,
            "tie_one_sided": crossing, "positive_control": positive, "huber_sgd": optimizer}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(run(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
