"""Deterministic offline checks of the starter's small numerical references.

Passing these checks establishes only the listed numerical identities at the
tested inputs. It does not establish QRKD effectiveness, reproduce a training
benchmark, validate an MPS backend, or demonstrate quantum advantage.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from .numerics import (
    MAX_DENSE_QUBITS,
    apply_cnot,
    apply_ry,
    directional_derivative,
    encode_state,
    fidelity,
    fidelity_kernel,
    norm_squared,
    purity,
    reduced_density,
    r1_analytic_kernel,
    zero_state,
)


DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": 1,
    "seed": 20261121,
    "widths": [1, 2, 3, 4, 6],
    "encoding_layers": 3,
    "repetitions": [1, 2],
    "pairs_per_width": 5,
    "kernel_abs_tolerance": 1e-10,
    "gradient_abs_tolerance": 1e-7,
    "gradient_step": 1e-6,
}


def _load_config(config_path: Path | None) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if config_path is not None:
        loaded = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("Smoke configuration must be a JSON object")
        unknown = set(loaded) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown smoke configuration fields: {sorted(unknown)}")
        config.update(loaded)
    if config["schema_version"] != 1:
        raise ValueError("Unsupported smoke configuration schema_version")
    for key in ("seed", "encoding_layers", "pairs_per_width"):
        if isinstance(config[key], bool) or not isinstance(config[key], int):
            raise ValueError(f"{key} must be an integer")
    if not 2 <= config["encoding_layers"] <= 16:
        raise ValueError("encoding_layers must be between 2 and 16 for these checks")
    if not 1 <= config["pairs_per_width"] <= 100:
        raise ValueError("pairs_per_width must be between 1 and 100")
    for key in ("widths", "repetitions"):
        if not isinstance(config[key], list) or not config[key]:
            raise ValueError(f"{key} must be a nonempty list")
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in config[key]):
            raise ValueError(f"{key} must contain positive integers")
        if len(set(config[key])) != len(config[key]):
            raise ValueError(f"{key} must not contain duplicate values")
    if max(config["widths"]) > MAX_DENSE_QUBITS:
        raise ValueError("Requested width exceeds the small dense reference limit")
    if max(config["repetitions"]) > 8:
        raise ValueError("Smoke repetitions are limited to 8")
    for key in ("kernel_abs_tolerance", "gradient_abs_tolerance", "gradient_step"):
        if isinstance(config[key], bool):
            raise ValueError(f"{key} must be a positive finite number")
        value = float(config[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number")
        config[key] = value
    return config


def run_smoke(output_dir: Path, config_path: Path | None = None) -> dict[str, Any]:
    """Run the inexpensive references and write ``smoke_results.json``.

    Results are deterministic for the configuration and Python numerical
    implementation. The caller owns the campaign/run manifest, timestamps,
    resource accounting, and selection of an immutable output directory.
    This function does not mutate the scientific question/claim catalogue.
    """
    config = _load_config(config_path)
    rng = random.Random(config["seed"])
    errors: dict[str, list[float]] = {
        "state_normalization": [],
        "fidelity_symmetry": [],
        "pure_fidelity_diagonal": [],
        "r1_analytic_equivalence": [],
        "final_entangler_cancellation": [],
        "angle_sum_invariance": [],
        "one_qubit_input_gradient": [],
    }

    for width in config["widths"]:
        for _ in range(config["pairs_per_width"]):
            dimension = width * config["encoding_layers"]
            features_a = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
            features_b = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
            errors["r1_analytic_equivalence"].append(
                abs(
                    fidelity_kernel(features_a, features_b, width, 1)
                    - r1_analytic_kernel(features_a, features_b, width)
                )
            )
            perturbed = features_a.copy()
            perturbed[0] += 0.375
            perturbed[width] -= 0.375
            for repetition in config["repetitions"]:
                state_a = encode_state(features_a, width, repetition)
                state_b = encode_state(features_b, width, repetition)
                kernel_ab = fidelity(state_a, state_b)
                errors["state_normalization"].extend(
                    [abs(norm_squared(state_a) - 1), abs(norm_squared(state_b) - 1)]
                )
                errors["fidelity_symmetry"].append(abs(kernel_ab - fidelity(state_b, state_a)))
                errors["pure_fidelity_diagonal"].extend(
                    [abs(fidelity(state_a, state_a) - 1), abs(fidelity(state_b, state_b) - 1)]
                )
                without_final = fidelity(
                    encode_state(features_a, width, repetition, final_entangler=False),
                    encode_state(features_b, width, repetition, final_entangler=False),
                )
                errors["final_entangler_cancellation"].append(abs(kernel_ab - without_final))
                errors["angle_sum_invariance"].append(
                    abs(kernel_ab - fidelity_kernel(perturbed, features_b, width, repetition))
                )

    for repetition in config["repetitions"]:
        for a, b in ((0.3, -0.6), (-0.7, 0.2), (1.1, -0.1)):
            numerical = directional_derivative(
                lambda point: fidelity_kernel(point, [b], 1, repetition),
                [a],
                [1.0],
                step=config["gradient_step"],
            )
            analytic = -(repetition / 2) * math.sin(repetition * (a - b))
            errors["one_qubit_input_gradient"].append(abs(numerical - analytic))

    checks: list[dict[str, Any]] = []
    meanings = {
        "state_normalization": "Unitary reference circuits preserve the input state norm.",
        "fidelity_symmetry": "Full pure-state fidelity is symmetric.",
        "pure_fidelity_diagonal": "Full normalized pure-state fidelity has unit diagonal.",
        "r1_analytic_equivalence": "Only the one-repetition kernel is compared with the product formula.",
        "final_entangler_cancellation": "Removing the common final entangler preserves fidelity, including r >= 2.",
        "angle_sum_invariance": "The specified same-axis encoding cannot distinguish perturbations preserving its angle sums.",
        "one_qubit_input_gradient": "Finite differences agree with a nonzero analytic input derivative.",
    }
    for identifier, values in errors.items():
        tolerance = config[
            "gradient_abs_tolerance" if identifier == "one_qubit_input_gradient" else "kernel_abs_tolerance"
        ]
        largest = max(values)
        checks.append(
            {
                "id": identifier,
                "passed": largest <= tolerance,
                "max_absolute_error": largest,
                "tolerance": tolerance,
                "sample_count": len(values),
                "interpretation": meanings[identifier],
            }
        )

    bell = apply_cnot(apply_ry(zero_state(2), 0, math.pi / 2), 0, 1)
    bell_purity = purity(reduced_density(bell, 0))
    checks.append(
        {
            "id": "projected_diagonal_is_purity",
            "passed": abs(bell_purity - 0.5) <= config["kernel_abs_tolerance"],
            "observed": bell_purity,
            "expected": 0.5,
            "tolerance": config["kernel_abs_tolerance"],
            "sample_count": 1,
            "interpretation": "A one-qubit marginal of a Bell state has self-overlap 1/2; projected diagonals need not be one.",
        }
    )

    # A concrete negative control catches accidental use of the r=1 formula
    # for the two-repetition construction. No random-search success is assumed.
    a, b = [0.2, 0.8], [-0.3, 0.4]
    r2_difference = abs(fidelity_kernel(a, b, 2, 2) - r1_analytic_kernel(a, b, 2))
    checks.append(
        {
            "id": "r1_formula_is_not_r2_formula",
            "passed": r2_difference > 1e-3,
            "absolute_difference": r2_difference,
            "minimum_distinguishing_difference": 1e-3,
            "sample_count": 1,
            "interpretation": "This fixed counterexample rejects substituting the product formula for the revised repeated construction.",
        }
    )

    toy_teacher = [0.0, math.pi / 3, math.pi]
    toy_student = [0.0, 2 * math.pi / 3, math.pi]
    toy_loss = sum(
        (
            fidelity_kernel([toy_student[i]], [toy_student[j]], 1)
            - fidelity_kernel([toy_teacher[i]], [toy_teacher[j]], 1)
        ) ** 2
        for i, j in ((0, 1), (0, 2), (1, 2))
    ) / 3
    checks.append(
        {
            "id": "relational_loss_toy",
            "passed": abs(toy_loss - 1 / 6) <= config["kernel_abs_tolerance"],
            "observed": toy_loss,
            "expected": 1 / 6,
            "tolerance": config["kernel_abs_tolerance"],
            "sample_count": 3,
            "interpretation": "The toy compares teacher-teacher and student-student pairs, not cross-model state fidelities.",
        }
    )

    passed_count = sum(bool(check["passed"]) for check in checks)
    result: dict[str, Any] = {
        "schema_version": 1,
        "kind": "numerical_smoke",
        "status": "passed" if passed_count == len(checks) else "failed",
        "passed": passed_count == len(checks),
        "configuration": config,
        "configuration_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "summary": {"checks": len(checks), "passed": passed_count, "failed": len(checks) - passed_count},
        "checks": checks,
        "scope": {
            "implementation": "Standard-library dense state-vector reference and analytic identities",
            "feature_assignment": "interleaved: feature j maps to qubit j modulo n",
            "basis": "qubit zero is the least-significant bit",
            "cnot_application_order": "(0,1), then (1,2), continuing to (n-2,n-1)",
            "claims_not_established": [
                "Reproduction of paper training results",
                "Nonzero gradients through a production PyTorch or hardware backend",
                "Correctness or scalability of an MPS implementation",
                "A student-learning improvement",
                "A quantum computational or practical advantage",
            ],
        },
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "smoke_results.json"
    temporary = output_dir / ".smoke_results.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return result
