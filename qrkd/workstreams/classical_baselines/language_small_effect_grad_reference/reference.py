"""Scalar binary64 AdamW reference and additive gradient Gram checks."""

from collections import defaultdict
import math
import re
import struct

NATIVE = dict(lr=5e-5, weight_decay=.01, betas=(.9, .999), eps=1e-8)
F32_MIN_NORMAL = 2. ** -126
F32_MIN_SUBNORMAL = 2. ** -149
GRAM_FIELDS = (
    "base_squares", "relation_squares", "combined_squares", "base_dot_relation",
    "base_dot_combined", "relation_dot_combined", "decomposition_error_squares",
)
COUNT_FIELDS = (
    "coordinates", "base_exact_zero", "relation_exact_zero", "combined_exact_zero",
    "nonzero_relation_directly_unchanged", "nonzero_relation_f32_add_unchanged",
)


def check_native_groups(groups, expected_parameter_ids):
    """Verify the native one-group configuration and canonical unique order."""
    if len(groups) != 1:
        raise ValueError("Native P8 used one optimizer parameter group")
    group, = groups
    expected = tuple(expected_parameter_ids)
    if len(set(expected)) != len(expected) or tuple(group["params"]) != expected:
        raise ValueError("Missing, duplicated or reordered unique optimizer parameter IDs")
    actual = {k: group[k] for k in NATIVE}
    actual["betas"] = tuple(actual["betas"])
    if actual != NATIVE or any(group.get(k, False) is not False for k in
                               ("amsgrad", "maximize", "capturable", "differentiable")):
        raise ValueError("Optimizer options differ from the native AdamW equation")
    if group.get("decoupled_weight_decay", True) is not True:
        raise ValueError("Native AdamW requires decoupled decay")
    for k in ("foreach", "fused"):
        if group.get(k) is not None:
            raise ValueError(f"Original pilot constructor left {k} as default")
    return actual


def state_kind(expected_steps, completed_steps, exp_avg, exp_avg_sq):
    """Classify one loaded optimizer slot; do not synthesize warm moments."""
    if type(expected_steps) is not int or expected_steps < 0:
        return "invalid_expected_steps"
    slots = completed_steps, exp_avg, exp_avg_sq
    if all(v is None for v in slots):
        return "cold_empty" if expected_steps == 0 else "missing_warm_state"
    if any(v is None for v in slots):
        return "incomplete"
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in slots):
        return "nonfinite_or_unsupported"
    if completed_steps != expected_steps:
        return "wrong_step"
    if exp_avg_sq < 0:
        return "negative_second_moment"
    if expected_steps == 0:
        return "explicit_zero_state" if exp_avg == exp_avg_sq == 0 else "unexpected_warm_moments"
    return "restored"


def ideal_delta(parameter, gradient, exp_avg, exp_avg_sq, completed_steps, *,
                lr=NATIVE["lr"], weight_decay=NATIVE["weight_decay"],
                betas=NATIVE["betas"], eps=NATIVE["eps"]):
    """Ideal one-coordinate AdamW displacement from a specified, fixed state."""
    if type(completed_steps) is not int or completed_steps < 0:
        raise ValueError("The number of completed AdamW steps must be a nonnegative integer")
    if not all(math.isfinite(v) for v in (parameter, exp_avg, exp_avg_sq)) or exp_avg_sq < 0:
        raise ValueError("Nonfinite or invalid stored state")
    if gradient is None:
        return 0.
    if not math.isfinite(gradient):
        raise ValueError("Nonfinite gradient belongs to the overflow/missing-update path")
    beta1, beta2 = betas
    t = completed_steps + 1
    m = (beta1 * exp_avg + (1. - beta1) * gradient) / (1. - beta1**t)
    v = (beta2 * exp_avg_sq + (1. - beta2) * gradient**2) / (1. - beta2**t)
    return -lr * weight_decay * parameter - lr * m / (math.sqrt(v) + eps)


def fp32(value):
    """Round a Python scalar to IEEE-754 binary32 without a Torch operation."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def fp32_ulp(value):
    """Return binary32 spacing at the magnitude of a finite value."""
    magnitude = abs(value)
    if magnitude < F32_MIN_NORMAL:
        return F32_MIN_SUBNORMAL
    return 2. ** (math.frexp(magnitude)[1] - 24)


def fp32_kind(value):
    if value is None:
        return "missing"
    represented = fp32(value)
    if not math.isfinite(value):
        return "observed_nonfinite"
    if not math.isfinite(represented):
        return "casts_to_nonfinite"
    if value == 0:
        return "observed_exact_zero"
    if represented == 0:
        return "nonzero_reference_casts_to_zero"
    if abs(represented) < F32_MIN_NORMAL:
        return "fp32_subnormal"
    return "fp32_normal"


def coordinate(parameter, base, relation, direct_combined, *, expected_steps,
               completed_steps=None, exp_avg=None, exp_avg_sq=None,
               base_after=None, combined_after=None):
    """Summarize one directly observed sparse coordinate and optional native updates."""
    status = state_kind(expected_steps, completed_steps, exp_avg, exp_avg_sq)
    out = {
        "state": status,
        "base_storage": fp32_kind(base),
        "relation_storage": fp32_kind(relation),
        "direct_combined_storage": fp32_kind(direct_combined),
        "ideal_base_delta": None,
        "ideal_combined_delta": None,
    }
    observed = base, relation, direct_combined
    if any(v is not None and not math.isfinite(v) for v in observed):
        out["projection_status"] = "nonfinite_gradient"
        return out
    nonzero_relation = relation is not None and relation != 0
    # Missing base gradient is distinct from an observed zero gradient.
    out["f32_composed_sum_unchanged"] = (
        bool(nonzero_relation and fp32(base + relation) == fp32(base)) if base is not None else None
    )
    out["direct_combined_equal_base_on_nonzero_relation"] = bool(
        nonzero_relation and base is not None and direct_combined == base)
    if status not in ("cold_empty", "explicit_zero_state", "restored"):
        out["projection_status"] = "no_valid_state"
        return out
    out["projection_status"] = "ok"
    m = 0. if status == "cold_empty" else exp_avg
    v = 0. if status == "cold_empty" else exp_avg_sq
    for name, grad, after in (("base", base, base_after), ("combined", direct_combined, combined_after)):
        ideal = ideal_delta(parameter, grad, m, v, expected_steps)
        out[f"ideal_{name}_delta"] = ideal
        out[f"ideal_{name}_storage_after_rounding"] = fp32(parameter + ideal)
        if after is not None:
            native_delta = float(after) - float(parameter)
            out[f"native_{name}_delta"] = native_delta
            out[f"nonzero_ideal_{name}_unchanged_in_storage"] = bool(ideal != 0 and native_delta == 0)
    return out


def grad_gram(base, relation, combined):
    """Make additive sufficient statistics from a small coordinate probe or chunk."""
    rows = list(zip(base, relation, combined, strict=True))
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError("Nonfinite gradient is outside Gram summaries")
    return {
        "coordinates": len(rows),
        "base_exact_zero": sum(b == 0 for b, _, _ in rows),
        "relation_exact_zero": sum(r == 0 for _, r, _ in rows),
        "combined_exact_zero": sum(c == 0 for _, _, c in rows),
        "nonzero_relation_directly_unchanged": sum(r != 0 and c == b for b, r, c in rows),
        "nonzero_relation_f32_add_unchanged": sum(r != 0 and fp32(b + r) == fp32(b) for b, r, _ in rows),
        "base_squares": math.fsum(b*b for b, _, _ in rows),
        "relation_squares": math.fsum(r*r for _, r, _ in rows),
        "combined_squares": math.fsum(c*c for _, _, c in rows),
        "base_dot_relation": math.fsum(b*r for b, r, _ in rows),
        "base_dot_combined": math.fsum(b*c for b, _, c in rows),
        "relation_dot_combined": math.fsum(r*c for _, r, c in rows),
        "decomposition_error_squares": math.fsum(((c-b)-r)**2 for b, r, c in rows),
    }


def merge_grams(parts):
    rows = tuple(parts)
    return {**{k: sum(r[k] for r in rows) for k in COUNT_FIELDS},
            **{k: math.fsum(r[k] for r in rows) for k in GRAM_FIELDS}}


def describe_gram(row):
    b, r, c = (math.sqrt(row[k]) for k in ("base_squares", "relation_squares", "combined_squares"))
    error = math.sqrt(row["decomposition_error_squares"])
    return {
        "base_l2": b, "weighted_relation_l2": r, "direct_combined_l2": c,
        "weighted_relation_over_base": r / b if b else None,
        "base_relation_cosine": row["base_dot_relation"] / (b*r) if b and r else None,
        "base_combined_cosine": row["base_dot_combined"] / (b*c) if b and c else None,
        "direct_decomposition_error_l2": error,
        "direct_decomposition_error_over_combined": error / c if c else None,
    }


def grouped_grams(named):
    """Partition every canonical unique GPT-2 parameter tensor exactly once."""
    groups = defaultdict(list)
    seen = set()
    for name, row in named:
        if name in seen or name == "lm_head.weight":
            raise ValueError("Duplicate tensor name or tied output alias")
        seen.add(name)
        if name in ("transformer.wte.weight", "transformer.wpe.weight"):
            layer = "embeddings"
        elif name.startswith("transformer.ln_f."):
            layer = "final_layer_norm"
        else:
            block = re.fullmatch(r"transformer\.h\.([0-5])\..+", name)
            if not block:
                raise ValueError(f"Unexpected P8 student parameter: {name}")
            layer = "block_" + block[1]
        groups[layer].append(row)
    layers = {name: merge_grams(rows) for name, rows in sorted(groups.items())}
    return {"global": merge_grams(layers.values()), "by_layer": layers}
