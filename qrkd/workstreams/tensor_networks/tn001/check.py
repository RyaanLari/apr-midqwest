"""Compare literal ungrouped gates at 80 digits with identities and the binary64 starter."""
import json
import sys
from pathlib import Path
import mpmath as mp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import numerics

mp.mp.dps = 80


def ry(v, q, n, theta):
    """q0 is the most significant bit here; the starter uses the opposite order."""
    mask = 1 << (n - 1 - q)
    c, s = mp.cos(theta/2), mp.sin(theta/2)
    return [c*z + (s if i & mask else -s)*v[i ^ mask] for i, z in enumerate(v)]


def layer(v, n, reverse):
    edges = list(range(n-1))
    for q in reversed(edges) if reverse else edges:
        control = 1 << (n - 1 - q)
        target = control >> 1
        v = [v[i ^ target] if i & control else v[i] for i in range(len(v))]
    return v


def literal(h, n, r, *, strip=False, before=False, reverse=False):
    v = [mp.mpf(1)] + [mp.mpf(0)]*((1 << n)-1)
    for k in range(r):
        if before:
            v = layer(v, n, reverse)
        for j, angle in enumerate(h):
            v = ry(v, j % n, n, angle)
        if not before and (not strip or k < r-1):
            v = layer(v, n, reverse)
    return v


def overlap(v, w):
    return mp.fdot(v, w)**2


def projected(v, w):
    # rho=v_matrix @ v_matrix.T. This evaluator only receives real states.
    half = len(v)//2
    a, b = mp.matrix([v[:half], v[half:]]), mp.matrix([w[:half], w[half:]])
    m = (a*a.T) * (b*b.T)
    return m[0,0] + m[1,1]


def shifted(x, changes):
    out = x.copy()
    for j, change in changes:
        out[j] += change
    return out


def strings(values):
    return {name: mp.nstr(value, 35) for name, value in values.items()}


def check():
    cfg = json.loads((ROOT / "research/protocols/TN-001-v1.json").read_text())
    eps = mp.mpf("1e-55")
    rows, changed, order_gaps = [], [], []
    for n in cfg["widths"]:
        h = [mp.mpf((7*j+3)%19-9)/8 for j in range(3*n)]
        y = [mp.mpf((5*j+11)%23-11)/8 for j in range(3*n)]
        a, b = ([mp.fsum(z[q::n]) for q in range(n)] for z in (h, y))
        delta = [u-v for u, v in zip(a, b)]
        factors = [mp.cos(d/2)**2 for d in delta]
        p_closed = (mp.mpf("0.5")*(1+mp.cos(a[0])*mp.cos(b[0])+
                    mp.sin(a[0])*mp.sin(b[0])*mp.sin(a[1])*mp.sin(b[1]))
                    if n >= 2 else mp.fprod(factors))
        for r in cfg["repetitions"]:
            v, w = literal(h, n, r), literal(y, n, r)
            value = overlap(v, w)
            null = literal(shifted(h, [(0, mp.mpf(3)/8), (n, -mp.mpf(3)/8)]), n, r)
            periodic = literal(shifted(h, [(0, 2*mp.pi)]), n, r)
            changed_value = overlap(literal(shifted(h, [(0, mp.mpf(3)/8)]), n, r), w)
            changed.append((r, abs(value-changed_value)))
            stripped = overlap(literal(h, n, r, strip=True), literal(y, n, r, strip=True))
            early = overlap(literal(h, n, r, before=True), literal(y, n, r, before=True))
            rev = overlap(literal(h, n, r, reverse=True), literal(y, n, r, reverse=True))
            order_gaps.append((r, abs(value-rev)))
            hp = {
                "ungrouped_vs_grouped_state": max(abs(z-t) for z,t in zip(v,literal(a,n,r))),
                "sum_preserving_state": max(abs(z-t) for z,t in zip(v,null)),
                "periodic_state_phase": max(abs((-1)**r*z-t) for z,t in zip(v,periodic)),
                "final_suffix": abs(value-stripped), "ER_RE_global": abs(value-early)}
            if r == 1:
                hp.update(r1_closed=abs(value-mp.fprod(factors)),
                          projected_closed=abs(projected(v,w)-p_closed))
            binary = numerics.fidelity_kernel(list(map(float,h)),list(map(float,y)),n,r)
            binary_error = abs(binary-value)
            assert max(hp.values()) <= eps and binary_error <= cfg["fp64_tolerance"]
            # Compare the same directional derivative in two coordinates assigned to q0.
            step = mp.mpf(cfg["derivative_step"].split()[0])
            slopes = []
            for j in [0, n]:
                up, down = (overlap(literal(shifted(h, [(j, sign*step)]),n,r),w)
                            for sign in (1, -1))
                slopes.append((up-down)/(2*step))
            derivative_errors = {"same_wire_partial_difference": abs(slopes[0]-slopes[1])}
            if r == 1:
                derivative_errors["r1_analytic_partial"] = abs(slopes[0]+mp.sin(delta[0])*mp.fprod(factors[1:])/2)
            assert max(derivative_errors.values()) < mp.mpf("1e-44")
            rows.append({"n":n, "r":r, "absolute_errors":strings(hp),
                         "binary64_starter_error":float(binary_error),
                         "derivative_errors":strings(derivative_errors),
                         "deliberate_sum_change":float(abs(value-changed_value)),
                         "reversed_staircase_change":float(abs(value-rev))})
    assert all(max(gap for depth,gap in changed if depth == r) > mp.mpf("1e-8") for r in [1,2])
    assert max(gap for depth,gap in order_gaps if depth == 2) > mp.mpf("1e-8")
    x, y = [0,0], [mp.pi/2,0]
    v = literal(y,2,1)
    before = literal(y,2,1,strip=True)
    noncommuting = ry([mp.cos(mp.pi/4), -mp.sin(mp.pi/4)], 0, 1, -mp.pi/2)
    witnesses = {
        "r1_fidelity":overlap(literal(x,2,1),v),
        "r2_fidelity":overlap(literal(x,2,2),literal(y,2,2)),
        "r2_all_entanglers_removed":overlap(literal(x,2,1),literal([mp.pi,0],2,1,strip=True)),
        "pre_CNOT_purity":projected(before,before), "post_CNOT_purity":projected(v,v),
        "sum_zero_interleaved_Z_vs_zero":overlap(noncommuting,[1,0]),
        "different_final_I_and_X":overlap([1,0],[0,1])}
    expect = [mp.mpf("0.5"),mp.mpf("0.25"),0,1,mp.mpf("0.5"),0,0]
    assert all(abs(z-e)<eps for z,e in zip(witnesses.values(),expect,strict=True))
    return {"protocol":cfg["protocol_id"],"precision_digits":mp.mp.dps,
            "comparisons":rows,"exact_witness_observations":strings(witnesses)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
