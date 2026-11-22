"""Compare independently derived dense witnesses to the frozen TN-005 adapter."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch

from check import central, close
from two_block import final_state


COMMIT = "a14115a6c8ef1096911c063f973859594a44a1e6"


def load_backend():
    filename = "src/qrkd/truncated_mps.py"
    for dependency in ("dense", "mps"):
        path = f"src/qrkd/{dependency}.py"
        oid = subprocess.check_output(["git", "rev-parse", f"{COMMIT}:{path}"], text=True)
        local = subprocess.check_output(["git", "hash-object", path], text=True)
        assert oid == local, f"Dependency differs: {path}"
    source = subprocess.check_output(["git", "show", f"{COMMIT}:{filename}"])
    name = "qrkd.truncated_mps_independent_check"
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(source, f"{COMMIT}:{filename}", "exec"), mod.__dict__)
    return mod, hashlib.sha256(source).hexdigest()


def all_coordinate_reference(angles, cap):
    def score(params):
        q, y = (final_state(*row, cap) for row in params)
        return float(abs(np.vdot(q, y))**2)
    gradient = np.empty_like(angles)
    for coordinate in np.ndindex(angles.shape):
        def perturb(delta):
            values = angles.copy()
            values[coordinate] += delta
            return score(values)
        gradient[coordinate] = central(perturb, 0., 1e-5)
    return gradient


def run():
    mod, sha = load_backend()
    pairs = torch.tensor([[0, 1]], dtype=torch.long)
    cotangent = torch.ones(1, dtype=torch.float64)
    x = torch.tensor([[0., math.pi/6], [math.pi/4, math.pi/2]], dtype=torch.float64)
    result = {"backend_commit": COMMIT, "backend_blob_sha256": sha, "torch": str(torch.__version__)}
    for cap, deriv in ((1, 3/16), (2, 3/8)):
        spec, execution = mod.KernelSpec(2, 2, "fidelity"), mod.TruncationSpec(cap)
        scored = mod.pair_values(x, pairs, spec, execution)
        grad = mod.input_vjp(x, pairs, cotangent, spec, execution).numpy()
        fd = all_coordinate_reference(x.numpy(), cap)
        close(scored.values.item(), 1/8, 1e-12)
        close(grad[0, 0], deriv, 1e-12)
        assert np.max(np.abs(fd-grad)) < 1e-8
        result[f"cap{cap}"] = {
            "value": scored.values.item(), "vjp": grad.tolist(), "independent_fd": fd.tolist(),
            "max_absolute_error_vs_own_function_fd": float(np.max(np.abs(fd-grad))),
            "metadata": scored.metadata,
        }
    # First-wire HS with fixed |0><0| for the comparator also gives c² on the exact path.
    z = torch.tensor([[math.pi/2, 0.], [0., 0.]], dtype=torch.float64)
    projected = mod.KernelSpec(2, 1, "first_wire_hs")
    try:
        mod.input_vjp(z, pairs, cotangent, projected, mod.TruncationSpec(1))
    except mod.UnsupportedTruncationGradient as exc:
        result["tie_error"] = exc.event
    else:
        raise AssertionError("Expected unsupported derivative at Schmidt tie")
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(run(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
