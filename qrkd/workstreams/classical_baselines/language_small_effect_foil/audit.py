"""Synthetic, no-update check of the conditional Gaussian through native train_update."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from adapter import ARM, MARGIN, bind, confirmation_prefix

HERE = Path(__file__).resolve().parent
ROSTER_COMMIT = "139f918c2803b6510c646f822b76e91fe64e1165"
ROSTER_PATH = "workstreams/tensor_networks/language_small_effect_roster/roster.json"
sys.path.insert(0, str(HERE.parent / "language_small_effect_kernel"))
from audit import (
    GradientMeter, HIST, ObservationOnlyScaler, SyntheticLM, Window, fixture_windows,
    git, grad_compare, native, sha, torch,
)
from qrkd.comparative_design import Trial


def setup_sources(directory):
    assets = {
        "roster_source": git(ROSTER_PATH, ROSTER_COMMIT),
        "objective_source": git(HIST + "runner/objective.py"),
        "native_route_source": git(HIST + "gpu/runner/route.py"),
    }
    paths = {}
    for name, raw in assets.items():
        path = directory / (name + (".json" if name == "roster_source" else ".py"))
        path.write_bytes(raw)
        paths[name] = path
    paths["exact_route_source"] = HERE.parent / "language_small_effect_kernel" / "exact_route.py"
    paths["gaussian_source"] = HERE.parent / "language_small_effect_kernel" / "conditional_gaussian.py"
    return paths, json.loads(assets["roster_source"])


def refusal(fn, text):
    try:
        fn()
    except ValueError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError("An invalid foil binding was accepted")


def hypothetical_release(paths, roster):
    actual = tuple(row["master_seed"] for row in roster["confirmation"])
    # These arbitrary effect and budget numbers exercise guards only.
    fields = {
        "planned_pairs": 9,
        "completed_confirmation_seeds": actual[:9],
        "mean_effect_nats": -MARGIN,
        "upper95_nats": -.0002,
        "authorized_outer_seconds": 1.,
    }
    rejects = {
        "upper_endpoint_zero": ({"upper95_nats": 0.}, "criterion"),
        "mean_too_small": ({"mean_effect_nats": -.001}, "criterion"),
        "missing_budget": ({"authorized_outer_seconds": 0.}, "budget"),
        "nonfinite": ({"upper95_nats": -float("inf")}, "finite"),
        "truncated_confirmation": ({"completed_confirmation_seeds": actual[:8]}, "complete"),
        "changed_locked_order": ({"completed_confirmation_seeds": actual[1:10]}, "locked"),
        "too_few_seeds": ({"planned_pairs": 7}, "8 to 72"),
        "too_many_seeds": ({"planned_pairs": 73}, "8 to 72"),
    }
    for overrides, text in rejects.values():
        refusal(lambda: confirmation_prefix(paths["roster_source"], **(fields | overrides)), text)
    refusal(lambda: bind(native, **(paths | {"gaussian_source": paths["exact_route_source"]}), **fields),
            "digest")
    actor, receipt = bind(native, **paths, **fields)
    assert actor.arm == receipt["arm"] == ARM
    assert actor.evaluate is native.evaluate and receipt["eligible_ordered_seeds"] == actual[:8]
    return actor, receipt, actual[8], list(rejects) + ["changed_gaussian_source"]


def direct_kernel(hidden, predictors, edges):
    """Independent definition starting from raw hidden rows, using separate wire vectors."""
    bins = hidden[0, list(predictors)].double().reshape(len(predictors), 32, -1).mean(-1)
    divisor = bins.square().sum(-1).sqrt().clamp_min(1e-12)
    angles = torch.stack([bins[:, q::4].sum(dim=-1) / divisor for q in range(4)], dim=-1)
    return torch.stack([(-(angles[i] - angles[j]).square().sum() / 4.).exp() for i, j in edges])


def oracle(student, teacher, windows, predictors, edges):
    owned = sum(w.owned for w in windows)
    base, ce_sum, kd_sum = 0., 0., 0.
    for row, window in enumerate(windows):
        ids = torch.tensor([window.ids])
        attention = torch.ones_like(ids, dtype=torch.bool)
        hs = student.transformer(ids, attention, False, True).last_hidden_state
        with torch.no_grad():
            ht = teacher.transformer(ids, attention, False, True).last_hidden_state
        if row == 0:
            raw = hs.new_zeros(())
            if edges:
                live = direct_kernel(hs, predictors, edges)
                fixed = direct_kernel(ht, predictors, edges)
                # Both heat kernels are in [0,1]. Delta-1 Huber is in its quadratic branch.
                raw = (live - fixed).square().mean() / 2
        start = window.first_target - window.start
        s = student.lm_head(hs[0, start-1:-1])
        t = teacher.lm_head(ht[0, start-1:-1])
        labels = ids[0, start:]
        ce = -s.log_softmax(-1).gather(1, labels[:, None]).sum()
        teacher_log = (t / 2.).log_softmax(-1)
        kd = 4. * (teacher_log.exp() * (teacher_log - (s / 2.).log_softmax(-1))).sum()
        base = base + (.5 * ce + .5 * kd) / owned
        ce_sum += ce.item()
        kd_sum += kd.item()
    params = tuple(student.parameters())
    base_gradient = torch.autograd.grad(base, params, retain_graph=bool(raw.requires_grad))
    if raw.requires_grad:
        relation_gradient = torch.autograd.grad(.025 * raw, params)
    else:
        relation_gradient = tuple(torch.zeros_like(p) for p in params)
    total_gradient = tuple(b + r for b, r in zip(base_gradient, relation_gradient, strict=True))
    norm = math.sqrt(sum(float(r.double().square().sum()) for r in relation_gradient))
    return dict(owned=owned, ce=ce_sum, kd=kd_sum, base=base.item(), raw=raw.item(),
                weighted_relation_gradient_norm=norm), base_gradient, total_gradient


def run_case(name, teacher, student, windows, predictors, edges, actor, trial, disallowed_seed):
    spec = {"n_qubits": 4, "logical_rows": 4, "microbatch_rows": 1, "head_tile_tokens": 3}
    losses = {"huber_delta": 1., "rkd_distance_weight": 1., "rkd_angle_weight": 2.}
    before = tuple(p.detach().clone() for m in (student, teacher) for p in m.parameters())
    native_hook = native._semantic_terms

    def probe(entry, definition):
        recorder = GradientMeter(student)
        receipt = entry.train_update(teacher, student, recorder, ObservationOnlyScaler(),
                                     windows, 0, spec, losses, definition, {})
        assert native._semantic_terms is native_hook and recorder.saved is not None
        return receipt, recorder.saved

    if name == "four_predictors":
        refusal(lambda: probe(actor, replace(trial, seed=disallowed_seed)), "first eight")
        refusal(lambda: probe(actor, replace(trial, family="trig_r1")), "explicit trial identity")
        refusal(lambda: probe(actor, replace(trial, relation_coefficient=4.)), "native sparse recipe")
    kd = replace(trial, family="ordinary_kd", slot=3, relation_coefficient=0.)
    base, base_gradient = probe(native, kd)
    foil, foil_gradient = probe(actor, trial)
    expected, base_reference, foil_reference = oracle(student, teacher, windows, predictors, edges)
    assert base["relation"] is None
    assert all(foil[k] == base[k] for k in ("task_ce_sum", "kd_sum", "valid_targets"))
    plan = foil["relation"]
    assert [k["offset"] for k in plan["keys"]] == [windows[0].start + p for p in predictors]
    assert plan["pairs"] == list(edges)
    assert set(plan["raw_losses"]) == ({"relation"} if edges else set())
    assert expected["owned"] == foil["valid_targets"]
    for key, ref in (("task_ce_sum", "ce"), ("kd_sum", "kd")):
        assert math.isclose(foil[key], expected[ref], rel_tol=8e-7, abs_tol=1e-6)
    actual_raw = plan["raw_losses"].get("relation", 0)
    assert math.isclose(actual_raw, expected["raw"], rel_tol=5e-6, abs_tol=1e-9)
    assert math.isclose(foil["objective"], expected["base"] + .025 * expected["raw"], abs_tol=8e-7)
    metrics = dict(base=grad_compare(base_gradient, base_reference), foil=grad_compare(foil_gradient, foil_reference))
    assert all(x["relative_l2"] < 6e-7 for x in metrics.values())
    if edges:
        assert expected["weighted_relation_gradient_norm"] > 1e-6
        assert grad_compare(foil_gradient, base_gradient)["relative_l2"] > 1e-6
    else:
        assert foil["objective"] == base["objective"]
        assert all(torch.equal(a, b) for a, b in zip(foil_gradient, base_gradient, strict=True))
    assert all(p.grad is None for p in teacher.parameters())
    after = (p for m in (student, teacher) for p in m.parameters())
    assert all(torch.equal(q, p) for q, p in zip(before, after, strict=True))
    return dict(ordinary=base, foil=foil, independent_reference=expected,
                relative_raw_parameter_gradient_errors=metrics, weight_bytes_unchanged=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(209837)
    teacher = SyntheticLM(768).eval().requires_grad_(False)
    student = SyntheticLM(384).train()
    original = fixture_windows()
    with TemporaryDirectory(prefix="gaussian-foil-", dir=args.output.resolve().parent) as directory:
        source_paths, roster = setup_sources(Path(directory))
        actor, receipt, ninth, invalid = hypothetical_release(source_paths, roster)
        trial = Trial("trial", "utility", ARM, 0, receipt["eligible_ordered_seeds"][0], 2., .5, .025, 1.)
        cases = {
            "four_predictors": (original, (1, 3, 6, 7), ((0, 1), (1, 2), (0, 1), (2, 3))),
            "three_predictors": ((Window("synthetic:train:short", 0, 0, 4, (1, 3, 7, 5, 11, 0, 9)), *original[1:]),
                                 (3, 4, 5), ((0, 1), (1, 2), (0, 1))),
            "one_predictor": ((Window("synthetic:train:one", 0, 0, 4, (1, 3, 7, 5, 11)), *original[1:]),
                               (3,), ()),
        }
        result = {
            "scope": "synthetic CPU plumbing only, release thresholds tested with fabricated scalar inputs",
            "torch": torch.__version__,
            "adapter_sha256": sha((HERE / "adapter.py").read_bytes()),
            "hypothetical_release_source_and_seed_receipt": receipt,
            "explicit_refusals": invalid + ["ninth_seed", "wrong_family", "modified_lambda"],
            "cases": {name: run_case(name, teacher, student, *case, actor, trial, ninth)
                      for name, case in cases.items()},
            "cuda_initialized": torch.cuda.is_initialized(),
            "optimizer_updates": 0,
            "trained_model_weight_loads": 0,
            "pilot_or_confirmation_outcomes_read": 0,
        }
    assert not result["cuda_initialized"]
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Gaussian foil native gradients and dormant release checks passed.")


if __name__ == "__main__":
    main()
