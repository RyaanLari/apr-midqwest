"""Replay the frozen pilot wrapper with real CPU GradScaler and zero-LR toy AdamW."""
import argparse
import ast
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from audit import (
    HIST, OBJECTIVE_SHA, ROUTE_SHA, SyntheticLM, fixture_windows, git,
    grad_compare, native, oracle, sha, torch,
)
from exact_route import bind

REV = "1a6da8202b293373c2217439e9f437c4c02f0e92"
FOLDER = "workstreams/experiments/language_small_effect/"
AMP = "workstreams/experiments/language_minilm_recovery/amp_observer.py"
UTILITY = "workstreams/experiments/language_utility/run.py"


def digest(data):
    return sha(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def load_sources(directory):
    source = {name: git(FOLDER + name, REV) for name in ("contract.py", "fit.py", "run_pilot.py")}
    source["amp_observer.py"] = git(AMP, REV)
    for file, raw in source.items():
        (directory / file).write_bytes(raw)
    sys.path.insert(0, str(directory))
    try:
        import run_pilot
        import fit
        import amp_observer
    finally:
        sys.path.remove(str(directory))
    dependencies = run_pilot.DEPENDENCIES
    assert sha(source["amp_observer.py"]) == dependencies["amp_observer"]
    assert sha(Path(__file__).with_name("exact_route.py").read_bytes()) == dependencies["exact_route"]
    old = {
        "objective": git(HIST + "runner/objective.py"),
        "route": git(HIST + "gpu/runner/route.py"),
    }
    assert sha(old["objective"]) == dependencies["objective"] == OBJECTIVE_SHA
    assert sha(old["route"]) == dependencies["route"] == ROUTE_SHA
    for file, raw in old.items():
        (directory / (file + ".py")).write_bytes(raw)
    utility = git(UTILITY, REV)
    run = ast.unparse(ast.parse(source["run_pilot.py"]))
    fit_text = ast.unparse(ast.parse(source["fit.py"]))
    util = ast.unparse(ast.parse(utility))
    assert "treatment, _, kernel = binder.bind(native, args.objective, args.route)" in run
    assert "actor = native if arm == KD else treatment" in run
    assert "report = train_and_score(args, util, helper, base, actor, observer" in run
    assert "slots['ordinary_kd' if arm == KD else 'registered_trig_r1']" in fit_text
    assert "scaler = torch.amp.GradScaler('cuda', enabled=True)" in fit_text
    assert "batches[step]" in fit_text
    assert "need((base_trial.beta, base_trial.temperature, base_trial.relation_coefficient, r1.beta, r1.temperature, r1.relation_coefficient, r1.scale) == (0.5, 2, 0, 0.5, 2, 0.025, 1)" in util
    actor, _, identity = bind(native, directory / "objective.py", directory / "route.py")
    return run_pilot, fit, actor, amp_observer, {
        "driver_commit": REV,
        "source_sha256": {name: sha(raw) for name, raw in source.items()},
        "utility_recipe_sha256": sha(utility),
        "binder_sha256": dependencies["exact_route"],
        "historical_kernel": identity,
    }


def fixture(pilot, fit, actor, observer):
    torch.manual_seed(209837)
    teacher = SyntheticLM(768).eval().requires_grad_(False)
    initial = SyntheticLM(384).state_dict()
    windows = fixture_windows()
    spec = {"n_qubits": 4, "logical_rows": 4, "microbatch_rows": 1, "head_tile_tokens": 3}
    losses = {"huber_delta": 1., "rkd_distance_weight": 1., "rkd_angle_weight": 2.}
    reg = {"native_training": {"language": spec}, "losses": losses}
    cfg = SimpleNamespace(eos_token_id=0)
    # Stub out GPU synchronization and memory calls only. The observer's CPU
    # RNG, optimizer post-hook, found-inf and version checks remain live.
    cuda_outer = SimpleNamespace(**dict.fromkeys((
        "synchronize", "reset_peak_memory_stats", "memory_allocated",
        "memory_reserved", "max_memory_allocated", "max_memory_reserved",
    ), lambda _: 0))
    base = SimpleNamespace(torch=SimpleNamespace(cuda=cuda_outer, get_rng_state=torch.get_rng_state,
                                                  set_rng_state=torch.set_rng_state), digest=digest)
    use_trial = lambda family, slot, coefficient: SimpleNamespace(
        family=family, slot=slot, relation_coefficient=coefficient, beta=.5, temperature=2, scale=1.)
    ordinary = use_trial("ordinary_kd", 3, 0.)
    row_l2 = use_trial("trig_r1", 0, .025)
    output = {}
    for arm, runner, trial in ((pilot.KD, native, ordinary), (pilot.L2, actor, row_l2)):
        student = SyntheticLM(384)
        student.load_state_dict(initial)
        student.transformer.h = (SimpleNamespace(attn=SimpleNamespace(
            c_attn=SimpleNamespace(weight=student.transformer.mix.weight))),)
        analytic, base_adjoint, treatment_adjoint = oracle(student, teacher, windows)
        with torch.no_grad():
            hs, ht = (m.transformer(torch.tensor([windows[0].ids]),
                                    torch.ones((1, len(windows[0].ids)), dtype=torch.bool),
                                    False, True).last_hidden_state for m in (student, teacher))
            _, relation = native._semantic_terms(hs, ht, windows[0], row_l2, spec, losses, {})
        keys = {k: relation[k] for k in ("keys", "pairs", "triples")}
        expected = dict(owned_targets=analytic["owned"], pair_occurrences=4, relation_sha256=digest(keys))
        optimizer = torch.optim.AdamW(student.parameters(), lr=0.0)
        scaler = torch.amp.GradScaler("cpu")
        arguments = (base, runner, observer, teacher, student, optimizer, scaler, windows,
                     cfg, reg, trial, arm, expected, 1)

        def overflow_hook(adjoint):
            torch.rand(1)
            return torch.full_like(adjoint, float("inf"))

        rng = torch.get_rng_state()
        with student.transformer.mix.bias.register_hook(overflow_hook):
            skipped_values, skipped = fit.observe_route(*arguments)
        assert skipped["outcome"] == "amp_skip" and not optimizer.state
        assert skipped["optimizer_step_calls"] == 0 and skipped["amp_found_inf"] == [("cpu", 1.)]
        assert skipped["amp_before"]["scale"] == 65536. and skipped["amp_after"]["scale"] == 32768.
        assert torch.equal(rng, torch.get_rng_state())
        values, applied = fit.observe_route(*arguments)
        assert applied["outcome"] == "applied" and applied["optimizer_step_calls"] == 1
        assert applied["amp_found_inf"] == [("cpu", 0.)] and applied["adam_step_after"] == 1
        term = analytic["base"] + (analytic["weighted_relation"] if arm == pilot.L2 else 0.)
        assert math.isclose(values["objective"], term, abs_tol=5e-7)
        gradients = grad_compare(tuple(p.grad for p in student.parameters()),
                                 treatment_adjoint if arm == pilot.L2 else base_adjoint)
        assert gradients["relative_l2"] < 8e-7 and gradients["coordinate_count"] == 158976
        assert all(torch.equal(value, initial[key]) for key, value in student.state_dict().items())
        assert all(p.grad is None for p in teacher.parameters())
        for key in ("objective", "task_ce_sum", "kd_sum", "valid_targets", "relation"):
            assert values[key] == skipped_values[key]
        output[arm] = {
            "owned_targets": values["valid_targets"], "task_ce_sum": values["task_ce_sum"],
            "kd_sum": values["kd_sum"], "objective": values["objective"],
            "raw_relation": None if values["relation"] is None else values["relation"]["raw_losses"],
            "gradient_vs_oracle": gradients,
            "verified_skip_restore": skipped["retry_rng_hashes"],
            "amp_scale_before_and_after_skip": [skipped["amp_before"]["scale"], skipped["amp_after"]["scale"]],
            "found_inf_on_forced_skip_then_apply": [skipped["amp_found_inf"], applied["amp_found_inf"]],
            "optimizer_callbacks_on_skip_then_apply": [skipped["optimizer_step_calls"], applied["optimizer_step_calls"]],
            "native_adam_terminal_counter": applied["adam_step_after"],
            "student_weight_bytes_changed": False,
        }
    assert output[pilot.KD]["raw_relation"] is None and set(output[pilot.L2]["raw_relation"]) == {"relation"}
    for key in ("owned_targets", "task_ce_sum", "kd_sum"):
        assert output[pilot.KD][key] == output[pilot.L2][key]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory(prefix="p8-driver-", dir=args.output.resolve().parent) as directory:
        pilot, fit, actor, observer, source = load_sources(Path(directory))
        arms = fixture(pilot, fit, actor, observer)
    assert not torch.cuda.is_initialized()
    result = dict(decision="accepted_scoped_numeric_source", review_agent="01a20188-578d-7c50-9e0a-8b861cdf3f46",
                  scope="dispatch, exact objective, ordinary comparator, and AMP observer logic",
                  workload="synthetic CPU toy, CPU AMP device with zero-LR AdamW, no CUDA or model weights",
                  amp_scope="native pilot source sets CUDA FP16 and GradScaler; test uses real CPU GradScaler with injected overflow",
                  torch=torch.__version__, driver=source, arms=arms, development_results_read=False)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Frozen pilot wrapper numeric/AMP checks passed.")


if __name__ == "__main__":
    main()
