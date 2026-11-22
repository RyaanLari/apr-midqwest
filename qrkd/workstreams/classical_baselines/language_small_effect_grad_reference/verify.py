"""Replay an independent native AdamW fixture and hash-check score-free retention."""

import argparse
import ast
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import struct
import subprocess
import time

import torch

from reference import (
    NATIVE, check_native_groups, coordinate, describe_gram, fp32, fp32_kind, fp32_ulp, grad_gram,
    grouped_grams, ideal_delta, state_kind,
)

HERE = Path(__file__).resolve().parent
SOURCES = {
    "1a6da82:workstreams/experiments/language_small_effect/fit.py":
        "06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
    "1a6da82:workstreams/experiments/language_efficiency/benchmark.py":
        "5bd95e91a38e798fb39dbe5a1f3650358b4ba606e5e099e5fdb4f21ecb33f50b",
    "de70cf1:src/qrkd/comparative_language.py":
        "2c99de7bd447d8d28357e5f769b5816dff2890c2a638780791f8cfad66cb91ab",
    "de70cf1:src/qrkd/comparative_language_train.py":
        "81f0cb1246181a27c1251de68b17c05659e607dc6b8b6f449e9135e6c52d538f",
    "de70cf1:src/qrkd/language_training.py":
        "5a8ce2e647eab6437dc65eee9b256b09c2d36f3976188eaa065e03b0521f7c51",
    "de70cf1:scripts/run_comparative_language.py":
        "bd92dd15286f8daa10e98b61cd5c55be43376da3ff232cb381d945ac45bc015a",
}
ROSTER = ("139f918c2803b6510c646f822b76e91fe64e1165:"
          "workstreams/tensor_networks/language_small_effect_roster/roster.json")
STATUS = ("a5b959a64123d3cccdf5e2bd74ed76523183980c:"
          "handoff/language-small-effect-v1/peer/audit/postlock-pilot/public-status.json")


def source(ref, expected):
    raw = subprocess.check_output(["git", "show", ref], cwd=HERE)
    assert sha256(raw).hexdigest() == expected
    return raw


def source_metadata():
    parsed = {ref: ast.parse(source(ref, digest)) for ref, digest in SOURCES.items()}
    fit, helper, setup, update, train, runner = parsed.values()
    config_node = next(n.value for n in setup.body if isinstance(n, ast.Assign) and
                       any(isinstance(k, ast.Name) and k.id == "ADAMW" for k in n.targets))
    assert ast.literal_eval(config_node) == NATIVE
    texts = tuple(ast.unparse(n) for n in (fit, helper, update, train, runner))
    assert "torch.optim.AdamW(student.parameters(), **base.ADAMW)" in texts[0]
    assert "torch.amp.GradScaler('cuda', enabled=True)" in texts[0]
    assert "torch.backends.cuda.matmul.allow_tf32 = False" in texts[1]
    update_text = ast.unparse(next(n for n in update.body if getattr(n, "name", "") == "train_update"))
    for exact in ("scaler.scale(loss).backward()", "scaler.step(optimizer)", "scaler.update()"):
        assert exact in update_text
    assert "clip_grad" not in update_text and "unscale_(" not in update_text
    assert "torch.autocast('cuda', dtype=torch.float16)" in texts[3]
    assert "from qrkd.comparative_language import ADAMW," in texts[4]
    save = next(n for n in ast.walk(fit) if isinstance(n, ast.Call)
                and getattr(n.func, "id", None) == "atomic_save")
    keys = tuple(k.value for k in save.args[1].keys)
    assert set(keys) == {"identity_sha256", "label", "step", "owned", "skips", "physical_attempts",
                         "physical_targets", "student", "optimizer", "amp", "cpu_rng", "cuda_rng"}
    roster_sha = "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
    status_sha = "d5f82c83276f15fa01068d7badaf5cabc7bcc263b27185cac14d87a089541c9b"
    roster, terminal = (json.loads(source(ref, digest)) for ref, digest in ((ROSTER, roster_sha), (STATUS, status_sha)))
    seeds = [r["master_seed"] for r in roster["pilot"][:2]]
    assert seeds == [1109163036, 1459189960]
    assert terminal["execution_id"] == "W2-SMALL-R1-P8" and terminal["status"] == "complete"
    assert terminal["source_sha256"]["fit.py"] == next(iter(SOURCES.values()))
    selected = [row for row in terminal["sealed_arms"] if row["seed"] in seeds]
    assert [(r["seed"], r["arm"]) for r in selected] == [
        (row["master_seed"], arm) for row in roster["pilot"][:2] for arm in row["arm_order"]]
    availability_ref = ("42d7526a5b8dc44be358044b0361484edc662b34:"
                        "handoff/language-small-effect-v1/peer/audit/PILOT-STATE-AVAILABILITY.json")
    availability_sha = "8b4c2fbb599b40ebf247bf2b32cd4e5407566542881622e393f01cdfafc7d007"
    available = json.loads(source(availability_ref, availability_sha))
    inventory = {row["master_seed"]: row for row in available["seeds"]}
    assert set(inventory) == set(seeds)
    coverage = []
    for r in selected:
        assert (r["scientific_updates"], r["owned_training_targets"], r["verified_amp_skips"]) == (127, 32976, 0)
        current = inventory[r["seed"]]
        arm_stat = current["arms"][r["arm"]]
        assert current["initial_student_tensor_sha256"] == r["initialization_sha256"]
        assert arm_stat["stat_bytes"] == r["checkpoint_bytes"]
        assert arm_stat["recorded_checkpoint_sha256"] == r["checkpoint_sha256"]
        coverage.append({**{k: r[k] for k in ("seed", "arm", "checkpoint_sha256", "checkpoint_bytes",
                                              "initialization_sha256", "scientific_updates", "teacher_sha256")},
                         "current_peer_stat_bytes": arm_stat["stat_bytes"]})
    return {
        "source_sha256": SOURCES, "roster_sha256": roster_sha, "public_status_sha256": status_sha,
        "native_adamw": NATIVE, "optimizer_groups": 1, "gradient_clipping": None,
        "checkpoint_schema_keys": keys, "checkpoint_schema_has_historical_gradients": False,
        "source_autocast_dtype": "cuda float16",
        "local_grad_scaler_default_init": inspect.signature(torch.amp.GradScaler).parameters["init_scale"].default,
        "first_two_seeds": seeds, "endpoint_terminal_seals": coverage,
        "current_peer_availability_ref": availability_ref,
        "current_peer_availability_sha256": availability_sha,
        "current_peer_checkpoint_content_rehashed": False,
        "cold_checkpoint_binaries_present": False,
        "checkpoint_schema_scope": "native save and score-free endpoint digests; current peer bytes not opened",
    }


def native_once(dtype, params, grad, completed, first, second):
    p = torch.nn.Parameter(torch.tensor(params, dtype=dtype))
    opt = torch.optim.AdamW([p], **NATIVE)
    if completed:
        opt.state[p] = {
            "step": torch.tensor(float(completed), dtype=torch.float32),
            "exp_avg": torch.tensor(first, dtype=dtype), "exp_avg_sq": torch.tensor(second, dtype=dtype),
        }
    settings = opt.state_dict()
    check_native_groups(settings["param_groups"], [0])
    if grad is not None:
        p.grad = torch.tensor(grad, dtype=dtype)
    before = p.detach().clone()
    opt.step()
    called = opt.state.get(p, {})
    assert (int(called["step"]) if called else 0) == completed + int(grad is not None)
    return before.tolist(), p.detach().tolist()


def fixture(dtype, completed, params, base, weighted, first, second):
    def store(xs):
        return torch.tensor(xs, dtype=dtype).tolist()

    p, b, r, m, v = map(store, (params, base, weighted, first, second))
    direct = store([x+y for x, y in zip(b, r, strict=True)])
    pb, native_base = native_once(dtype, p, b, completed, m, v)
    pc, native_combined = native_once(dtype, p, direct, completed, m, v)
    assert pb == pc == p
    rows = []
    for fields in zip(p, b, r, direct, m, v, native_base, native_combined, strict=True):
        w, g, h, c, mm, vv, after_b, after_c = fields
        report = coordinate(w, g, h, c, expected_steps=completed,
                            completed_steps=completed if completed else None,
                            exp_avg=mm if completed else None, exp_avg_sq=vv if completed else None,
                            base_after=after_b, combined_after=after_c)
        dbc = (report["ideal_base_delta"], report["ideal_combined_delta"])
        for after, ideal in zip((after_b, after_c), dbc, strict=True):
            expected = w + ideal
            if dtype == torch.float32:
                assert abs(after - expected) <= 4 * max(fp32_ulp(w), fp32_ulp(expected))
            else:
                assert abs(after - expected) <= 8 * max(math.ulp(w), math.ulp(expected))
        report["probe_inputs"] = {"parameter": w, "base_gradient": g, "weighted_relation_gradient": h,
                                  "direct_combined_gradient": c, "restored_first_moment": mm,
                                  "restored_second_moment": vv}
        rows.append(report)
    delta_base = [a - w for a, w in zip(native_base, p, strict=True)]
    delta_combined = [a - w for a, w in zip(native_combined, p, strict=True)]
    delta_relation = [c - b for b, c in zip(delta_base, delta_combined, strict=True)]
    return {
        "dtype": str(dtype), "completed_steps": completed, "hypothetical_step": completed + 1,
        "coordinate_probes": rows,
        "max_abs_ideal_vs_realized_displacement": max(
            abs(row[f"ideal_{branch}_delta"] - row[f"native_{branch}_delta"])
            for row in rows for branch in ("base", "combined")
        ),
        "gradients": describe_gram(grad_gram(b, r, direct)),
        "realized_native_step_changes": describe_gram(grad_gram(delta_base, delta_relation, delta_combined)),
    }


def spacing_checks():
    """Get every expected binary32 spacing from neighboring wire bit patterns."""
    magnitudes = (
        0x00000000, 0x00000001, 0x00000002, 0x00400000,
        0x007FFFFE, 0x007FFFFF, 0x00800000, 0x00800001,
        0x00FFFFFF, 0x01000000, 0x3F7FFFFF, 0x3F800000,
        0x3F800001, 0x3FFFFFFF, 0x40000000,
    )

    def decode(bits):
        return struct.unpack(">f", bits.to_bytes(4, "big"))[0]

    comparisons = []
    for sign in (0, 0x80000000):
        for magnitude in magnitudes:
            bits = sign | magnitude
            present = decode(bits)
            neighbor = decode(bits + 1)
            if magnitude == 0:
                assert math.copysign(1., present) == (-1. if sign else 1.)
            expected = abs(neighbor - present)
            found = fp32_ulp(present)
            assert found == expected, (hex(bits), found, expected)
            # Ideal binary64 inputs can be smaller than the least representable
            # binary32 subnormal. Keep the same spacing in this interval.
            if magnitude == 0:
                assert fp32_ulp(neighbor / 4.) == expected
            comparisons.append({"bits": f"0x{bits:08x}", "value": present,
                                "away_from_zero_neighbor": neighbor, "spacing": found})
    return {"bit_pattern_comparisons": comparisons,
            "signed_magnitudes_above_zero_below_min_subnormal": 2}


def edge_checks():
    states = {
        "cold_empty": (0,None,None,None), "missing_warm_state": (127,None,None,None),
        "incomplete": (127,127,.01,None), "wrong_step": (127,126,.01,.02),
        "negative_second_moment": (127,127,.01,-.02), "restored": (127,127,.01,.02),
        "explicit_zero_state": (0,0,0.,0.), "unexpected_warm_moments": (0,0,.01,0.),
        "nonfinite_or_unsupported": (127,127,.01,math.inf),
    }
    assert all(state_kind(*t) == k for k, t in states.items())
    for step in (0, 127):
        before, absent = native_once(torch.float32, [1.], None, step, [.01], [.02])
        _, zero = native_once(torch.float32, [1.], [0.], step, [.01], [.02])
        assert absent == before and zero != before
        m, v = (.01, .02) if step else (0., 0.)
        assert ideal_delta(1., None, m, v, step) == 0.
        assert ideal_delta(1., 0., m, v, step) != 0.
    shared = torch.nn.Module()
    shared.token_embedding = torch.nn.Embedding(3, 2)
    shared.output_head = torch.nn.Linear(2, 3, bias=False)
    shared.output_head.weight = shared.token_embedding.weight
    opt = torch.optim.AdamW(shared.parameters(), **NATIVE)
    assert len(tuple(shared.parameters())) == 1
    assert len(list(shared.named_parameters(remove_duplicate=False))) == 2
    check_native_groups(opt.state_dict()["param_groups"], [0])
    # A nonzero ideal step can disappear when the two rounded native operations
    # leave the stored parameter unchanged.
    g = fp32(-1e-10)
    before, after = native_once(torch.float32, [1.], [g], 0, [0.], [0.])
    cancellation = coordinate(before[0], g, 0., g, expected_steps=0, base_after=after[0])
    assert cancellation["nonzero_ideal_base_unchanged_in_storage"]
    center, h = torch.tensor(1.0).item(), 2. ** -26
    tiny = coordinate(center, 1., h, 1., expected_steps=0)
    assert tiny["f32_composed_sum_unchanged"] and tiny["direct_combined_equal_base_on_nonzero_relation"]
    tiny_moment = coordinate(1., 0., 2.**-140, 2.**-140, expected_steps=127)
    assert tiny_moment["projection_status"] == "no_valid_state" and tiny_moment["ideal_base_delta"] is None
    projected = coordinate(1., .1, 0., math.inf, expected_steps=0)
    assert projected["projection_status"] == "nonfinite_gradient"
    p = [None, 0., 2.**-151, 2.**-140, 2.**-126, math.inf]
    kinds = [fp32_kind(x) for x in p]
    assert kinds == ["missing", "observed_exact_zero", "nonzero_reference_casts_to_zero",
                     "fp32_subnormal", "fp32_normal", "observed_nonfinite"]
    return {"slot_classifiers_tested": sorted(states), "storage_classifiers_tested": kinds,
            "missing_grad_skips_vs_explicit_zero_updates_at_steps": [0,127],
            "tied_optimization_group_unique_count": 1,
            "nonzero_ideal_unchanged_in_storage": cancellation,
            "rounded_relation_addition_refused_as_alone_proof_of_underflow": True}


def group_check():
    data = [
        ("transformer.wte.weight", [1., -2.], [-.25,1.5], [.75,-.5]),
        ("transformer.h.0.attn.c_attn.weight", [0.,3.], [0.,.5], [0.,3.5]),
        ("transformer.h.5.ln_1.bias", [-1.,.125], [.5,-.375], [-.5,-.25]),
        ("transformer.ln_f.weight", [0.], [0.], [0.]),
    ]
    stats = [(name, grad_gram(b, r, c)) for name, b, r, c in data]
    grouped = grouped_grams(stats)
    by_layer = {k: describe_gram(v) for k, v in grouped["by_layer"].items()}
    g = grouped["global"]
    assert g["base_squares"] == 15.015625 and g["relation_squares"] == 2.953125 and g["base_dot_relation"] == -2.296875
    assert g["combined_squares"] == g["base_squares"] + g["relation_squares"] + 2*g["base_dot_relation"]
    assert g["decomposition_error_squares"] == 0. and g["coordinates"] == 7
    assert by_layer["final_layer_norm"]["base_relation_cosine"] is None
    for bad in (stats + [stats[0]], stats + [("lm_head.weight", stats[0][1])]):
        try:
            grouped_grams(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("A tied alias or duplicate was counted twice.")
    return {"sufficient_statistics": grouped, "global": describe_gram(g), "by_layer": by_layer}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    params = [-1.25, .375, 1e-31, -.2, 0., .0625, 1e-15]
    gradients = [.4, -.125, 1e-25, 0., 2e-8, 1e-6, -.03125]
    rel = [2e-8, .002, 2e-27, 0., -1e-8, 2e-10, .0625]
    moments = [.003, -.001, .0, -.0001, .0, -.0009, -.00008]
    variance = [.0005, .001, .0, .0009, .0, .002, .001]
    cases = [fixture(dtype, t, params, gradients, rel, moments if t else [0.]*len(params),
                     variance if t else [0.]*len(params))
             for dtype in (torch.float64, torch.float32) for t in (0, 127)]
    result = dict(scope="CPU synthetic AdamW and native source/score-free retention metadata",
                  torch=str(torch.__version__), metadata=source_metadata(), adamw_cases=cases,
                  edge_checks=edge_checks(), fp32_spacing_checks=spacing_checks(), additive_layer_checks=group_check(),
                  no_gpu=not torch.cuda.is_initialized(), archives_or_checkpoints_loaded=0, scores_read=0,
                  wall_s=time.perf_counter()-start)
    assert result["no_gpu"]
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("P8 native optimizer and independent CPU formula checks passed.")


if __name__ == "__main__":
    main()
