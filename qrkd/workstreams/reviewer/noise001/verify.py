"""Independent compiled Pauli-transfer simulation, input finite differences and retained shot audit."""
import os

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.transpiler import CouplingMap

SC = {
    "ideal": (0, 0, 0),
    "readout": (0, 0, 0.04),
    "moderate": (0.0004, 0.006, 0.01),
    "stress": (0.002, 0.035, 0.04),
}
PAULI = [
    np.eye(2),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
]
IND = np.arange(256)
DIG = (IND[:, None] // (4 ** np.arange(4))) % 4
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1
CHAR = (-1.0) ** (BITS @ BITS.T)
Z = 1 - 2 * BITS
read = lambda p: json.loads(p.read_bytes())


def signature(method):
    return (
        1 if method == "S01-R1" else 2,
        method.startswith("EXT-"),
        "STAR" in method,
        "HS1ZZ" in method,
    )


def slots(raw, method):
    r, ext, _, _ = signature(method)
    t = (
        np.pi
        / 2
        * np.tanh(raw / np.sqrt(1 + np.mean(raw**2, axis=-1, keepdims=True)))
        if ext
        else raw[..., :4] + raw[..., 4:]
    )
    return np.tile(t, (1, r))


def compile_map(method, layout, basis):
    r, ext, star, proj = signature(method)
    g = 4 * r * (1 + ext)
    pars = ParameterVector("probe", g * (1 if proj else 2))

    def side(start):
        circuit = QuantumCircuit(4)
        for layer in range(r):
            offset = start + 4 * (1 + ext) * layer
            for q in range(4):
                circuit.ry(pars[offset + q], q)
                if ext:
                    circuit.rz(pars[offset + 4 + q], q)
            if proj or layer + 1 < r:
                for target in (1, 2, 3):
                    circuit.cx(0 if star else target - 1, target)
        return circuit

    c = QuantumCircuit(4, 4)
    c.compose(side(0), inplace=True)
    if proj:
        if basis in ("X", "Y"):
            for q in range(4):
                if basis == "Y":
                    c.sdg(q)
                c.h(q)
    else:
        c.compose(side(g).inverse(), inplace=True)
    c.measure(range(4), range(4))
    coupling = (
        CouplingMap.from_full(4)
        if layout == "complete"
        else CouplingMap.from_line(4, bidirectional=True)
    )
    c = transpile(
        c,
        basis_gates=["rz", "sx", "x", "cx"],
        coupling_map=coupling,
        initial_layout=list(range(4)),
        optimization_level=0,
        routing_method="basic",
        seed_transpiler=732061,
    )
    ops = []
    end = {}
    counts = Counter()
    for inst in c.data:
        typ = inst.operation.name
        wires = tuple(c.find_bit(b).index for b in inst.qubits)
        counts[typ] += 1
        if typ == "measure":
            end[c.find_bit(inst.clbits[0]).index] = wires[0]
            continue
        intercept = 0
        slopes = []
        if typ == "rz":
            expr = inst.operation.params[0]
            variables = list(getattr(expr, "parameters", []))
            intercept = (
                float(expr.bind({v: 0 for v in variables}))
                if variables
                else float(expr)
            )
            slopes = [(list(pars).index(v), float(expr.gradient(v))) for v in variables]
        ops.append((typ, wires, intercept, slopes))
    receipt = dict(
        counts=dict(counts),
        depth_native_excluding_measure=c.depth(lambda z: z.operation.name != "measure"),
        depth_cx=c.depth(lambda z: z.operation.name == "cx"),
        logical_to_final_physical={str(k): v for k, v in end.items()},
    )
    return ops, end, receipt


@lru_cache(None)
def permute(name, wires):
    m = len(wires)
    dim = 2**m
    x = PAULI[1]
    if name == "cx":
        u = np.eye(dim)[np.arange(4) ^ ((np.arange(4) & 1) << 1)]
    else:
        u = x if name == "x" else ((1 + 1j) * np.eye(2) + (1 - 1j) * x) / 2
    word = []
    for n in range(4**m):
        p = np.eye(1)
        for j in reversed(range(m)):
            p = np.kron(p, PAULI[(n // (4**j)) % 4])
        word.append(p)
    code = []
    sgn = []
    for p in word:
        mat = u.conj().T @ p @ u
        coeff = np.array([np.trace(q @ mat).real / dim for q in word])
        j = np.argmax(abs(coeff))
        assert np.isclose(abs(coeff[j]), 1)
        code.append(j)
        sgn.append(round(coeff[j]))
    local = DIG[:, wires] @ (4 ** np.arange(m))
    transformed = np.array(code)[local]
    ix = IND.copy()
    for j, q in enumerate(wires):
        ix += (((transformed // 4**j) % 4) - DIG[:, q]) * 4**q
    return ix, np.array(sgn)[local], local > 0


def evolve(circuit, parameters):
    ops, end, receipt = circuit
    n = len(parameters)
    v = (
        np.broadcast_to(np.all((DIG == 0) | (DIG == 3), axis=1), (3, n, 256))
        .astype(float)
        .copy()
    )
    for name, ws, base, slopes in ops:
        if name == "rz":
            angle = base + sum(
                (k * parameters[:, i] for i, k in slopes), start=np.zeros(n)
            )
            q = ws[0]
            ix = np.flatnonzero(DIG[:, q] == 1)
            iy = ix + 4**q
            px, py = v[:, :, ix].copy(), v[:, :, iy].copy()
            co = np.cos(angle)[None, :, None]
            si = np.sin(angle)[None, :, None]
            v[:, :, ix] = co * px - si * py
            v[:, :, iy] = si * px + co * py
        else:
            idx, sign, weight = permute(name, ws)
            v = v[:, :, idx] * sign
            for k, scenario in enumerate(("moderate", "stress"), 1):
                err = SC[scenario][int(name == "cx")]
                v[k, :, weight] *= 1 - err
    logical_z = 3 * BITS @ np.array([4 ** end[q] for q in range(4)])
    out = {}
    for scenario, (p1, p2, e) in SC.items():
        k = {"ideal": 0, "readout": 0, "moderate": 1, "stress": 2}[scenario]
        survival = (1 - p1) ** (
            receipt["counts"].get("sx", 0) + receipt["counts"].get("x", 0)
        ) * (1 - p2) ** receipt["counts"].get("cx", 0)
        factors = (1 - 2 * e) ** BITS.sum(1)
        for model in ("local", "classical"):
            if model == "local":
                z = v[k][:, logical_z].copy()
            else:
                z = v[0][:, logical_z].copy()
                z[:, 1:] *= survival
            out[scenario, model, "raw"] = z * factors
            out[scenario, model, "corrected"] = z
    return out


def pair_values(method, maps, left, right):
    projected = signature(method)[3]
    a, b = slots(left, method), slots(right, method)
    if not projected:
        results = evolve(maps["return"], np.concatenate((a, b), axis=1))
        return {k: z.mean(1) for k, z in results.items()}
    both = np.concatenate((a, b))
    perbasis = {basis: evolve(m, both) for basis, m in maps.items()}
    out = {}
    for key in perbasis["Z"]:
        single = [perbasis[axis][key][:, 1 << np.arange(4)] for axis in ("X", "Y", "Z")]
        zz = perbasis["Z"][key][:, np.array([3, 6, 12])]
        v = np.concatenate(single + [zz], axis=1)
        lhs, rhs = np.split(v, 2)
        out[key] = (
            0.5
            + (lhs[:, :12] * rhs[:, :12]).sum(1) / 16
            + (lhs[:, 12:] * rhs[:, 12:]).sum(1) / 12
        )
    return out


def main(store):
    folder = store / "NOISE-001-N1-20261122"
    manifest = read(folder / "manifest.json")
    for path, sha in manifest["output_sha256"].items():
        assert hashlib.sha256((folder / path).read_bytes()).hexdigest() == sha
    assert (
        manifest["qiskit"] == qiskit.__version__ == "1.4.5"
        and manifest["physical_shots"] == 0
    )
    src = read(folder / "inputs.json")
    s, t = map(np.asarray, (src["student"], src["teacher"]))
    pairs = np.array(list(combinations(range(4), 2)))
    assert pairs.tolist() == src["pairs"]
    i, j = pairs.T
    h = 3e-5
    worst = Counter()
    summ = {}
    shots = 0

    def verify(tag, x, y, eps):
        d = float(np.max(abs(np.asarray(x) - np.asarray(y))))
        assert d < eps, (tag, d, x, y)
        worst[tag] = max(worst[tag], d)

    for filename in sorted(folder.glob("*.npz")):
        method, topo = filename.stem.split(".")
        r, ext, star, proj = signature(method)
        rec = read(filename.with_suffix(".json"))
        basis = ("X", "Y", "Z") if proj else ("return",)
        circuit = {b: compile_map(method, topo, b) for b in basis}
        for b, (_, _, rct) in circuit.items():
            assert all(rec["compilation"][b][k] == v for k, v in rct.items()), (
                filename,
                b,
                rct,
            )
        # One joint forward evaluates all exact kernels and all +/- shifts of both endpoints in native coordinates.
        left = list(s[i]) + list(t[i])
        right = list(s[j]) + list(t[j])
        for side, k in product(range(2), range(8)):
            for d in (h, -h):
                a, b = s[0].copy(), s[1].copy()
                (a, b)[side][k] += d
                left.append(a)
                right.append(b)
        proc = pair_values(method, circuit, np.stack(left), np.stack(right))
        refg = None
        for scenario, (p1, p2, e) in SC.items():
            for mode in ("local", "classical"):
                reports = rec["exact"][scenario][mode]
                for route, field in (
                    ("raw", "raw_grad0"),
                    ("corrected", "assignment_mitigated_grad0"),
                ):
                    values = proc[scenario, mode, route]
                    st, te = values[:6], values[6:12]
                    if route == "raw":
                        verify("kernel", st, reports["student_kernel_six"], 1e-10)
                        verify("kernel", te, reports["teacher_kernel_six"], 1e-10)
                    else:
                        verify(
                            "assignment_inverse",
                            [st[0], te[0]],
                            [
                                reports["pair0_true_assignment_mitigated_student"],
                                reports["pair0_true_assignment_mitigated_teacher"],
                            ],
                            1e-10,
                        )
                    der = (values[12::2] - values[13::2]) / (2 * h)
                    g = np.clip(st[0] - te[0], -1, 1) * der
                    verify(
                        "native_gradient",
                        g,
                        np.asarray(reports[field]).reshape(-1),
                        1e-8,
                    )
                    if scenario == "ideal" and mode == "local" and route == "raw":
                        refg = g
                verify(
                    "inverse_norm",
                    reports["linear_inversion_infinity_norm"],
                    (1 - 2 * e) ** (-4),
                    1e-11,
                )
                verify(
                    "variance_bound",
                    reports["conservative_variance_scale_bound"],
                    (1 - 2 * e) ** (-8),
                    1e-11,
                )
                tv = max(
                    1
                    - (1 - p1)
                    ** (v[2]["counts"].get("sx", 0) + v[2]["counts"].get("x", 0))
                    * (1 - p2) ** v[2]["counts"].get("cx", 0)
                    * (1 - e) ** 4
                    for v in circuit.values()
                )
                bound = min(1, 4 * tv) if proj else tv
                verify(
                    "survival_bound",
                    bound,
                    reports["worst_case_unmitigated_kernel_error_bound"],
                    1e-11,
                )
        gslots = r * (8 if ext else 4)
        tags = (
            {"base": 6, "partner": 6, "teacher": 6, "shift": 12 * gslots}
            if proj
            else {"base": 1, "partner": 0, "teacher": 1, "shift": 4 * gslots}
        )
        assert tags == rec["settings"]
        total = sum(tags.values())
        for q in (256, 2048):
            count = rec["shots_per_setting"][str(q)]
            assert count["cold_shots"] == q * total and count["warm_shots"] == q * (
                total - tags["teacher"]
            )
            assert (
                count["calibration_increment_settings"] == 2
                and count["calibration_increment_shots"] == 16384
            )
            for gate, ng in count["cold_primitive_applications"].items():
                assert (
                    ng
                    == sum(ci[2]["counts"].get(gate, 0) for ci in circuit.values())
                    * (total // len(basis))
                    * q
                )
        with np.load(filename) as data:
            for tag in data.files:
                sc, model, q = tag.split(".")
                exact = proc["ideal", "local", "raw"]
                assert data[tag].shape == (2, 64, 18)
                for v, route in zip(data[tag], ("none", "calibrated")):
                    met = rec["simulated_shots"][tag][route]
                    for dim, name, truth in (
                        (0, "student", exact[0]),
                        (1, "teacher", exact[6]),
                    ):
                        verify(
                            "replicate_quantiles",
                            np.quantile(v[:, dim], [0.025, 0.975]),
                            met[name]["empirical_025_975"],
                            1e-11,
                        )
                        verify(
                            "sample_mean", v[:, dim].mean(), met[name]["mean"], 1e-11
                        )
                        verify(
                            "sample_rmse",
                            np.sqrt(np.mean((v[:, dim] - truth) ** 2)),
                            met[name]["rmse"],
                            1e-10,
                        )
                    rel = np.sqrt(
                        np.mean(np.sum((v[:, 2:] - refg) ** 2, axis=1))
                    ) / np.linalg.norm(refg)
                    verify(
                        "sample_gradient_relative_rms",
                        rel,
                        met["gradient"]["relative_rms_l2"],
                        2e-7,
                    )
                    shots += len(v)
        local = rec["exact"]["stress"]["local"]
        q = rec["simulated_shots"]["stress.local.2048"]
        summ[filename.stem] = {
            "native_depth": max(
                x[2]["depth_native_excluding_measure"] for x in circuit.values()
            ),
            "cx": max(x[2]["counts"].get("cx", 0) for x in circuit.values()),
            "stress_kernel_rmse": local["rmse_student_six"],
            "stress_gradient_relative_rms_raw": q["none"]["gradient"][
                "relative_rms_l2"
            ],
            "stress_gradient_relative_rms_calibrated": q["calibrated"]["gradient"][
                "relative_rms_l2"
            ],
        }
    return {
        "compiled_routes": len(summ),
        "scenario_model_pairs": 8 * len(summ),
        "reduced_shot_vectors": shots,
        "methods": summ,
        "max_error": dict(worst),
        "qiskit_version": qiskit.__version__,
        "physical_shots": 0,
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
