"""Run the preregistered TN-003-C1 parity check against an exact Git revision."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qrkd import dense
from qrkd.path_transfer import two_block_fidelity


def from_commit(rev: str):
    source = subprocess.check_output(["git", "show", f"{rev}:src/qrkd/mps.py"], cwd=ROOT)
    module = types.ModuleType("qrkd._pinned_mps")
    module.__package__ = "qrkd"
    sys.modules[module.__name__] = module
    exec(compile(source, f"{rev}:src/qrkd/mps.py", "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def evaluate_backend(module, which, bank, direction, n):
    live = torch.tensor(bank, dtype=torch.float64, requires_grad=True)
    pairs = torch.tensor([[0, 1]], dtype=torch.long)
    value = module.pair_values(live, pairs, module.KernelSpec(n, 2), which).values[0]
    grad, = torch.autograd.grad(value, live)
    tangent = (grad * torch.tensor(direction, dtype=torch.float64)).sum()
    return [value.item(), tangent.item()]


def check_case(mps, n, seed, kind, null_direction):
    rng = random.Random(n * 131071 + seed)
    x = [rng.uniform(-0.9, 0.9) for _ in range(2 * n)]
    y = [rng.uniform(-0.9, 0.9) for _ in x]
    if kind == "near":
        y = [v + rng.uniform(-0.12, 0.12) for v in x]
    if kind == "self":
        y = list(x)
    direction = []
    for _ in range(2):
        v = [rng.uniform(-1, 1) for _ in x]
        if null_direction:
            v[n:] = [-z for z in v[:n]]
        length = math.hypot(*v)
        direction.append([z / length for z in v])

    def group(raw):
        return [math.fsum((raw[i], raw[i + n])) for i in range(n)]

    reference = two_block_fidelity(group(x), group(y), group(direction[0]), group(direction[1]))
    measurements = {label: evaluate_backend(mps, label, [x, y], direction, n)
                    for label in (mps.BACKEND, mps.FULL_BACKEND)}
    if n <= 9:
        measurements[dense.BACKEND] = evaluate_backend(dense, dense.BACKEND, [x, y], direction, n)
    errors = {k: [abs(result[0] - reference[0]), abs(result[1] - reference[1])]
              for k, result in measurements.items()}
    input_hash = hashlib.sha256(json.dumps([x, y, direction], separators=(",", ":")).encode()).hexdigest()
    return {"n_qubits": n, "seed": seed, "endpoints": kind, "null_direction": null_direction,
            "input_sha256": input_hash, "parity_reference": reference, "outputs": measurements,
            "absolute_errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol_file = ROOT / "research/protocols/TN-003-C1.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    seed_plan = protocol["cases"]
    tolerance = protocol["absolute_tolerances"]
    mps, source_hash = from_commit(protocol["producer_source"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    existing = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines()
    start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    cases = [check_case(mps, n, seed, kind, null)
             for n in seed_plan["widths"] for seed in seed_plan["seeds"]
             for kind in ("self", "independent", "near") for null in (False, True)]
    errors = [v for case in cases for v in case["absolute_errors"].values()]
    maximum = [max(error[idx] for error in errors) for idx in (0, 1)]
    test = two_block_fidelity([0.3], [-0.4], [0.7], [-0.8])
    expected = (math.cos(-0.7) ** 2, -math.sin(-1.4) * (-1.5))
    witness = two_block_fidelity([0.0, 0.0], [math.pi / 2, 0.0], [0.0, 0.0], [0.0, 0.0])
    controls = {"one_wire_value": abs(test[0] - expected[0]),
                "one_wire_tangent": abs(test[1] - expected[1]),
                "two_wire_witness": abs(witness[0] - 0.25)}
    passed = (maximum[0] <= tolerance["value"] and maximum[1] <= tolerance["directional_derivative"]
              and max(controls.values()) <= tolerance["value"])
    results = {"protocol": protocol["id"], "code_commit": commit, "dirty": existing,
               "source_commit": protocol["producer_source"], "mps_source_sha256": source_hash,
               "protocol_sha256": hashlib.sha256(protocol_file.read_bytes()).hexdigest(),
               "start_utc": start, "end_utc": datetime.now(timezone.utc).isoformat(),
               "pid": os.getpid(), "seconds": time.perf_counter() - t0,
               "runtime": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__,
                           "device": "cpu", "dtype": "float64", "threads": torch.get_num_threads()},
               "command": [sys.executable, *sys.argv], "case_count": len(cases),
               "backend_comparisons": len(errors), "algebraic_control_errors": controls,
               "maximum_absolute_errors": maximum, "passed": passed, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"{len(cases)} cases, {len(errors)} comparisons, maximum {maximum}, passed {passed}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
