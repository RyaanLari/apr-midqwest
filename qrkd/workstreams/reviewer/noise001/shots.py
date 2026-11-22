"""Regenerate correlated bitstrings and a fresh finite calibration for the named stress model."""
from verify import BITS, CHAR, compile_map, evolve, read, signature, slots
from pathlib import Path
import json
import sys
import numpy as np


def study(folder, method, layout, rng):
    d = read(folder / (method + "." + layout + ".json"))
    source = read(folder / "inputs.json")
    s, t = (np.asarray(source[k])[:2] for k in ("student", "teacher"))
    p, pt = slots(s, method), slots(t, method)
    G = p.shape[1]
    jac = np.zeros((2, G, 8))
    h = 2e-6
    for k in range(8):
        ds = np.zeros_like(s)
        ds[:, k] = h
        jac[:, :, k] = (slots(s + ds, method) - slots(s - ds, method)) / (2 * h)
    projected = signature(method)[3]
    bases = ("X", "Y", "Z") if projected else ("return",)
    tags = []
    angles = []

    def add(k, v):
        tags.append(k)
        angles.append(v)

    if projected:
        for tag, v in (("s", p), ("partner", p), ("t", pt)):
            for i in (0, 1):
                add((tag, i), v[i])
    else:
        add(("s",), p.flatten())
        add(("t",), pt.flatten())
    for side in range(2):
        for k in range(G):
            for sign in (-1, 1):
                changed = p.copy()
                changed[side, k] += sign * np.pi / 2
                add(
                    ("d", side, k, sign),
                    changed[side] if projected else changed.flatten(),
                )
    ids = {tag: i for i, tag in enumerate(tags)}
    dist = {}
    for basis in bases:
        moments = evolve(compile_map(method, layout, basis), np.stack(angles))
        for mode in ("local", "classical"):
            probs = moments["stress", mode, "raw"] @ CHAR / 16
            assert probs.min() > -1e-10
            probs = np.maximum(probs, 0)
            dist[mode, basis] = probs / probs.sum(1, keepdims=True)
    ref = np.asarray(d["exact"]["ideal"]["local"]["raw_grad0"]).ravel()
    weights = np.r_[np.ones(12) / 16, np.ones(3) / 12]
    R = 384
    archived = np.load(folder / (method + "." + layout + ".npz"))
    scores = {}
    max_z = 0.0
    for mode in ("local", "classical"):
        for q in (256, 2048):
            samples = {}
            ehat = rng.binomial(8192, 0.04, size=(R, 4, 2)).sum(2) / 16384
            for basis in bases:
                rows = [rng.multinomial(q, pr, size=R) for pr in dist[mode, basis]]
                samples[basis] = np.stack(rows, axis=1) @ CHAR / q
            for idx, est in enumerate((np.zeros_like(ehat), ehat)):
                attenuation = np.prod(
                    np.where(BITS[None, :, :] != 0, 1 - 2 * est[:, None, :], 1.0),
                    axis=2,
                )
                z = {basis: a / attenuation[:, None, :] for basis, a in samples.items()}
                if not projected:
                    value = z["return"].mean(axis=2)
                    sv, tv = value[:, ids[("s",)]], value[:, ids[("t",)]]

                    def fetch(i, k, sg):
                        return value[:, ids["d", i, k, sg]]

                else:
                    features = np.concatenate(
                        [z[b][:, :, 1 << np.arange(4)] for b in bases]
                        + [z["Z"][:, :, [3, 6, 12]]],
                        axis=2,
                    )

                    def kernel(k, l):
                        return 0.5 + (
                            features[:, ids[k]] * features[:, ids[l]] * weights
                        ).sum(1)

                    sv, tv = kernel(("s", 0), ("s", 1)), kernel(("t", 0), ("t", 1))

                    def fetch(i, k, sg):
                        return (
                            features[:, ids["d", i, k, sg]]
                            * weights
                            * features[:, ids["partner", 1 - i]]
                        ).sum(1)

                ds = np.stack(
                    [
                        np.stack(
                            [(fetch(i, k, 1) - fetch(i, k, -1)) / 2 for k in range(G)],
                            axis=1,
                        )
                        for i in (0, 1)
                    ],
                    axis=1,
                )
                grad = (
                    np.einsum("ris,isk->rik", ds, jac)
                    * np.clip(sv - tv, -1, 1)[:, None, None]
                ).reshape(R, 16)
                old = archived[f"stress.{mode}.{q}"][idx, :, 2:]
                err = np.sum((grad - ref) ** 2, axis=1)
                olderr = np.sum((old - ref) ** 2, axis=1)
                se = np.sqrt(err.var(ddof=1) / R + olderr.var(ddof=1) / len(olderr))
                distance = float(abs(err.mean() - olderr.mean()) / se)
                assert distance < 5.0, (method, layout, mode, q, idx, distance)
                max_z = max(max_z, distance)
                scores[f"{mode}/{q}/" + ("raw" if idx == 0 else "calibrated")] = float(
                    np.sqrt(err.mean()) / np.linalg.norm(ref)
                )
    return {
        "replicas": R,
        "max_MC_SE_difference_in_gradient_MSE": max_z,
        "relative_rms": scores,
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1]) / "NOISE-001-N1-20261122"
    rng = np.random.default_rng(39103)
    trials = (
        ("EXT-YZ2-STAR-F-v1", "complete"),
        ("EXT-YZ2-STAR-F-v1", "line"),
        ("EXT-YZ2-HS1ZZ-v1", "line"),
    )
    print(
        json.dumps({m + "." + l: study(folder, m, l, rng) for m, l in trials}, indent=2)
    )
