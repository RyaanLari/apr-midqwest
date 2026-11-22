"""Check the two-block suffix-cancelled witness independently of an MPS implementation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from check import rotation, state, central, close, STEPS


def final_state(first, second, cap):
    internal, _ = state(first, second, cap)
    return np.kron(rotation(first), rotation(second)) @ internal


def score(t, cap):
    reference = final_state(math.pi/4, math.pi/2, cap)
    query = final_state(t, math.pi/6, cap)
    return float(abs(np.vdot(reference, query))**2)


def run():
    results = {}
    for cap, slope in ((1, 3/16), (2, 3/8)):
        value = score(0., cap)
        close(value, 1/8, 1e-12)
        slopes = [central(lambda t: score(t, cap), 0., h) for h in STEPS]
        for numeric in slopes:
            close(numeric, slope, 1e-8)
        objective_slope = central(lambda t: score(t, cap)**2/2, 0., 1e-5)
        close(objective_slope, slope/8, 1e-9)
        results[f"cap{cap}"] = {
            "value": value, "analytic_derivative": slope, "central_derivatives": slopes,
            "huber_derivative": objective_slope, "sgd_step_eta_0.1": -.1*objective_slope,
        }
    for name, angles in (("query", (0., math.pi/6)), ("reference", (math.pi/4, math.pi/2))):
        _, s = state(*angles, 1)
        results[name + "_internal_singular_values"] = s.tolist()
        close(s[0], 1., 1e-12)
        close(s[1], 0., 1e-12)
    results["steps"] = STEPS
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(run(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
