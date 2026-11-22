"""Run the frozen EVAL evaluator suite, then independently mutate its consumers."""
from dataclasses import replace
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ref = "615f0810279886024f388cafce71ca10159bfc2c"
pkg = types.ModuleType("qrkd")
pkg.__path__ = []
sys.modules["qrkd"] = pkg


def frozen(name, path):
    code = subprocess.check_output(["git", "show", ref + ":" + path])
    subject = types.ModuleType(name)
    sys.modules[name] = subject
    exec(compile(code, path, "exec"), subject.__dict__)
    return subject


for name in ("numerics", "language_eval", "baselines", "features", "dense"):
    mod = frozen("qrkd." + name, "src/qrkd/" + name + ".py")
    setattr(pkg, name, mod)
cases = frozen("review_eval001_frozen", "tests/test_evaluation_fault_oracles.py")


def perform(label, suite, expected):
    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    assert not result.errors and not result.skipped, result.errors
    assert len(result.failures) == expected, (label, len(result.failures), result.failures)
    return {"test_methods": result.testsRun, "assertion_failures": len(result.failures)}


out = {"clean": perform("clean", unittest.defaultTestLoader.loadTestsFromModule(cases), 0)}
# Recreate target likelihood from explicit document content and left contexts.
rows = (([0,2,1,3,0,1], [0,0,2,2,3]), ([2,0,4], [0,0]), ([3,1], [0]))
joint = Fraction(1)
count = 0
for doc, starts in rows:
    for i, start in enumerate(starts,1):
        prefix = doc[start:i]
        best = (len(prefix) + sum(j*t for j,t in enumerate(prefix,1))) % 5
        prob = Fraction(1 + doc[i] + 7*(best == doc[i]), 22)
        joint *= prob
        count += 1
assert count == 8
observed = cases.LanguageFaults.observations
assert abs(-math.log(float(joint)) - observed["total_nll"]) < 1e-12
assert abs(float(1/joint)**(1/count) - observed["ppl"]) < 1e-12
out["joint_probability"] = str(joint)
out["ppl"] = observed["ppl"]
raw = json.loads((Path(sys.argv[1]) / "artifacts/EVAL-001-V1-20261122/metrics.json").read_bytes())
for name, expected in raw["learning"].items():
    current = cases.GradientFaults.observations[name]
    if name == "fault_witnesses":
        assert all(abs(x - current[k][z]) < 1e-14 for k, inner in expected.items() for z,x in inner.items())
    else:
        assert all(abs(x - current[k]) < 1e-14 for k,x in expected.items())
out["reconciled_learning_paths"] = len(raw["learning"]) - 1
dense = pkg.dense
original_pair = dense.pair_values
def wrong_derivative(*args, **kwargs):
    obj = original_pair(*args, **kwargs)
    return replace(obj, values=obj.values.detach() + 0.91 * (obj.values - obj.values.detach()))
def wrong_readout(x, p, spec, *args):
    return original_pair(x, p, replace(spec, measurement="fidelity"), *args)

with patch.object(dense, "pair_values", wrong_derivative):
    out["value_preserving_9_percent_vjp_shrink"] = perform("vjp", cases.GradientFaults("test_weight_liveness_derivative_and_step"), 3)
with patch.object(dense, "pair_values", wrong_readout):
    out["all_full_state_readouts"] = perform("readout", cases.GradientFaults("test_weight_liveness_derivative_and_step"), 1)
with patch.object(pkg.language_eval.PackedRow, "prediction_indices",
                  lambda row: tuple((i,i) for i,k in enumerate(row.target_keys) if k is not None)):
    out["predict_self_at_target"] = perform("shift", cases.LanguageFaults("test_hand_targets_and_faults"), 1)

print(json.dumps({"producer_code":ref, "stats":out},indent=2))
