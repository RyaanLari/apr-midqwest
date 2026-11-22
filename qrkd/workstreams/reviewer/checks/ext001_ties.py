"""Verify the total group order from A2 against independent exact keys."""
from itertools import permutations, product
import json
import subprocess
import types

ref = "cc8722c223d52d8a464d60f8c887af1492cb409e"
path = "workstreams/quantum_extensions/check_ext001_pilot_order.py"
module = types.ModuleType("extension_order")
exec(compile(subprocess.check_output(["git", "show", ref + ":" + path]), path, "exec"), module.__dict__)
choices = [("cold", 64), ("cold", 256), ("cold", None), ("conditional-cache", 32)]
ids = ["alpha", "beta", "delta", "gamma"]
cases = 0
for costs in product(choices, repeat=len(ids)):
    rows = list(zip(ids, costs))
    # All comparable integer medians are in exactly two ordered classes.
    # Construct the independent stable frontier by scanning classes, with
    # the whole-group fallback covering missing or out-of-scope records.
    if all(scope == "cold" and q is not None for scope, q in costs):
        expected = [k for target in [64, 256] for k, (_, value) in rows if value == target]
    else:
        expected = ids
    for order in permutations(rows):
        assert module.order_signal_tie(dict(order), "cold") == expected
        cases += 1
print(json.dumps({"producer": ref, "group_size": 4, "cost_assignments": 256,
                  "permutations_and_assignments": cases, "all_passed": True}, indent=2))
