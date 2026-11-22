"""Independent exact witnesses for what a finite within-model relation can identify."""
from fractions import Fraction as F
import json


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def gram(vectors):
    return [[dot(a, b) for b in vectors] for a in vectors]


def outer(vector):
    return [x * y for x in vector for y in vector]


def diff(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def triple(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def rotated_projectors():
    t = [(F(1), F(0)), (F(3, 5), F(4, 5)), (F(5, 13), F(12, 13))]
    s = [(-y, x) for x, y in t]
    pt, ps = [outer(x) for x in t], [outer(x) for x in s]
    assert all(dot(x, x) == 1 for x in t + s)
    assert len({tuple(p) for p in pt + ps}) == 6
    assert gram(pt) == gram(ps) and len(set(gram(pt)[0])) == 3
    assert [dot(a, b) for a, b in zip(pt, ps)] == [0, 0, 0]
    weights = [F(1, 7), F(2, 7), F(4, 7)]
    feature_mse = sum(w * dot(diff(x, y), diff(x, y)) for w, x, y in zip(weights, pt, ps))
    readout_mse = sum(w * (x[0] - y[0])**2 for w, x, y in zip(weights, pt, ps))
    assert feature_mse == 2 and readout_mse > 0
    return {"within_gram": gram(pt), "cross_fidelities": [0] * 3,
            "feature_mse": feature_mse, "shared_effect_mse": readout_mse, "weights": weights}


def reflected_bloch():
    # Three Pauli Bloch vectors. Transposition in the computational basis flips y.
    t = [(F(1), F(0), F(0)), (F(0), F(1), F(0)), (F(3, 5), F(0), F(4, 5))]
    s = [(x, -y, z) for x, y, z in t]
    assert gram(t) == gram(s)
    imag = [triple(*vectors) / 4 for vectors in (t, s)]
    real = (1 + dot(t[0], t[1]) + dot(t[1], t[2]) + dot(t[2], t[0])) / 4
    assert real == F(2, 5) and imag == [F(1, 5), F(-1, 5)]
    return {"triple_trace_real": real, "triple_trace_imag": imag}


def sparse_and_population():
    t = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    s = [t[0], t[1], t[0]]
    gt, gs = gram(t), gram(s)
    assert [gt[i][i+1] for i in range(2)] == [gs[i][i+1] for i in range(2)]
    full = sum((a-b)**2 for x, y in zip(gt, gs) for a, b in zip(x, y))
    assert full == 2
    # A common scalar head and equality on training inputs -1 and +1. The
    # student's triangular predictor 1-|x| differs at held-out input 0.
    mass = [F(1, 4), F(1, 2), F(1, 4)]
    gaps = [1 - abs(x) for x in [-1, 0, 1]]
    population = sum(p*g*g for p, g in zip(mass, gaps))
    assert gaps[0] == gaps[2] == 0 and population == F(1, 2)
    return {"path_graph_residual": 0, "full_residual_squared": full,
            "training_readout_mse": 0, "population_readout_mse": population}


print(json.dumps({"rotated_projectors": rotated_projectors(), "reflected_bloch": reflected_bloch(),
                  "sparse_and_population": sparse_and_population()}, default=str, indent=2))
