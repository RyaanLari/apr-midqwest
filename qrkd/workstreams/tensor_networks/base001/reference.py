"""Independent binary64 fixtures for six explicitly parameterized pair relations."""

import cmath
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("linear", "cosine", "rbf", "polynomial", "grouped_cos2", "gram_row_l2")


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def zeros_like(rows):
    return [[0.0] * len(row) for row in rows]


def gram_rows(features, pairs, cotangents):
    """Backpropagate through whole-batch row-normalization and both Gram factors."""
    gram = [[dot(x, y) for y in features] for x in features]
    norms = [math.sqrt(dot(row, row)) for row in gram]
    weights = zeros_like(gram)
    values = []
    for (i, j), weight in zip(pairs, cotangents, strict=True):
        values.append(gram[i][j] / norms[i] if norms[i] else 0.0)
        weights[i][j] += weight

    partial = zeros_like(gram)
    for i, norm in enumerate(norms):
        if norm:
            projection = dot(weights[i], gram[i]) / norm ** 2
            partial[i] = [(w - projection * g) / norm
                          for w, g in zip(weights[i], gram[i], strict=True)]
    vjp = [[sum((partial[i][j] + partial[j][i]) * x[k]
                for j, x in enumerate(features))
            for k in range(len(features[i]))] for i in range(len(features))]
    return values, vjp


def local_parts(name, x, y, config):
    """Return value and separate partial derivatives at both input endpoints."""
    xy = dot(x, y)
    if name == "linear":
        return xy, y, x
    if name == "polynomial":
        scale, degree = config["poly_gamma"], config["poly_degree"]
        base = scale * xy + config["poly_offset"]
        coeff = scale * degree * base ** (degree - 1)
        return base ** degree, [coeff * v for v in y], [coeff * v for v in x]
    if name == "cosine":
        xx, yy = dot(x, x), dot(y, y)
        if not xx or not yy:
            return 0.0, [0.0] * len(x), [0.0] * len(y)
        inv = 1.0 / math.sqrt(xx * yy)
        value = xy * inv
        return (value, [b * inv - value * a / xx for a, b in zip(x, y)],
                [a * inv - value * b / yy for a, b in zip(x, y)])

    difference = [a - b for a, b in zip(x, y, strict=True)]
    if name == "rbf":
        gamma = config["rbf_gamma"]
        value = math.exp(-gamma * dot(difference, difference))
        left = [-2 * gamma * value * d for d in difference]
    elif name == "grouped_cos2":
        groups = config["groups"]
        deltas = [sum(difference[j] for j in group) for group in groups]
        factors = [math.cos(d / 2) ** 2 for d in deltas]
        value = math.prod(factors)
        left = [0.0] * len(x)
        for g, group in enumerate(groups):
            # Removing the factor works even at a zero of cos(delta/2).
            derivative = -0.5 * math.sin(deltas[g]) * math.prod(factors[:g] + factors[g+1:])
            for j in group:
                left[j] = derivative
    else:
        raise ValueError(name)
    return value, left, [-d for d in left]


def analytic(name, features, pairs, cotangents, config):
    if name == "gram_row_l2":
        return gram_rows(features, pairs, cotangents)
    values, vjp = [], zeros_like(features)
    for (i, j), weight in zip(pairs, cotangents, strict=True):
        value, left, right = local_parts(name, features[i], features[j], config)
        values.append(value)
        for k in range(len(left)):
            vjp[i][k] += weight * left[k]
            vjp[j][k] += weight * right[k]
    return values, vjp


def independent_values(name, features, pairs, cfg):
    """A second forward path, holomorphic near the ordinary nonzero real fixture."""
    if name == "grouped_cos2":
        states = []
        for x in features:
            angles = [sum(x[j] for j in group) / 2 for group in cfg["groups"]]
            locals_ = [(cmath.cos(a), cmath.sin(a)) for a in angles]
            states.append([math.prod(term) for term in itertools.product(*locals_)])
        return [dot(states[i], states[j]) ** 2 for i, j in pairs]

    gram = [[dot(x, y) for y in features] for x in features]
    values = []
    for i, j in pairs:
        gij, gii, gjj = gram[i][j], gram[i][i], gram[j][j]
        if name == "linear":
            v = gij
        elif name == "gram_row_l2":
            v = gij / cmath.sqrt(sum(entry ** 2 for entry in gram[i]))
        elif name == "cosine":
            v = gij / (cmath.sqrt(gii) * cmath.sqrt(gjj))
        elif name == "rbf":
            v = cmath.exp(-cfg["rbf_gamma"] * (gii + gjj - 2 * gij))
        elif name == "polynomial":
            v = (cfg["poly_offset"] + gij * cfg["poly_gamma"]) ** cfg["poly_degree"]
        else:
            raise ValueError(name)
        values.append(v)
    return values


def complex_vjp(name, features, pairs, weights, cfg):
    step = cfg["complex_step"]
    vjp = zeros_like(features)
    for i, row in enumerate(features):
        for j in range(len(row)):
            changed = [r.copy() for r in features]
            changed[i][j] += step * 1j
            values = independent_values(name, changed, pairs, cfg)
            vjp[i][j] = dot(values, weights).imag / step
    return vjp


def max_error(a, b):
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)


def calculate(cfg):
    x, pairs, weights = cfg["features"], cfg["pairs"], cfg["cotangents"]
    tolerance = cfg["absolute_tolerance"]
    results = {}
    for name in NAMES:
        values, vjp = analytic(name, x, pairs, weights, cfg)
        second = independent_values(name, x, pairs, cfg)
        numeric_vjp = complex_vjp(name, x, pairs, weights, cfg)
        errors = {
            "max_abs_pair_value_error": max_error(values, second),
            "max_abs_input_vjp_error": max(max_error(a, b) for a, b in zip(vjp, numeric_vjp)),
        }
        assert all(e <= tolerance for e in errors.values()), (name, errors)
        results[name] = {"pair_values": values, "input_vjp": vjp, **errors}

    row, direction = cfg["null_row"], cfg["null_perturbation"]
    shifted = [r.copy() for r in x]
    shifted[row] = [a + b for a, b in zip(x[row], direction, strict=True)]
    shifted_values = independent_values("grouped_cos2", shifted, pairs, cfg)
    trig = results["grouped_cos2"]
    zv, zl, zr = local_parts("cosine", [0.0] * len(x[0]), x[1], cfg)
    ov, ol, _ = local_parts("grouped_cos2", [math.pi, 0, 0, 0, 0], [0.0]*5, cfg)
    empty = {name: analytic(name, x, [], [], cfg) for name in NAMES}
    edges = {
        "grouped_null_max_abs_pair_change": max_error(trig["pair_values"], shifted_values),
        "grouped_null_vjp_dot_direction": dot(trig["input_vjp"][row], direction),
        "zero_cosine_value_and_endpoint_vjps": [zv, zl, zr],
        "grouped_orthogonal_value_and_left_partial": [ov, ol],
        "empty_inputs_return_empty_values_and_zero_vjp":
            all(v == [] and g == zeros_like(x) for v, g in empty.values()),
        "unused_pair_row_full_gram_vjp_norm": math.sqrt(dot(
            results["gram_row_l2"]["input_vjp"][-1], results["gram_row_l2"]["input_vjp"][-1])),
    }
    assert edges["grouped_null_max_abs_pair_change"] <= tolerance
    assert abs(edges["grouped_null_vjp_dot_direction"]) <= tolerance
    assert [zv, *zl, *zr] == [0.0] * (1 + 2 * len(x[0]))
    assert max(abs(e) for e in [ov, *ol]) <= tolerance
    assert edges["empty_inputs_return_empty_values_and_zero_vjp"]
    assert edges["unused_pair_row_full_gram_vjp_norm"] > 1e-4
    return {"protocol": cfg["protocol"], "kernels": results, "edges": edges}


if __name__ == "__main__":
    config = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
    print(json.dumps(calculate(config), indent=2, allow_nan=False))
