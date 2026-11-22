"""Small independent mathematical oracles; these tests need only unittest."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from qrkd.numerics import (
    MAX_DENSE_QUBITS,
    angle_sums,
    apply_cnot,
    apply_ry,
    density_overlap,
    directional_derivative,
    encode_state,
    fidelity,
    fidelity_kernel,
    input_gradient,
    norm_squared,
    projected_kernel,
    purity,
    reduced_density,
    r1_analytic_kernel,
    zero_state,
)
from qrkd.smoke import run_smoke


class NumericalReferenceTests(unittest.TestCase):
    def assertStateClose(self, actual, expected, places=12):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(abs(a - b), 0.0, places=places)

    def test_ry_has_correct_sign_and_half_angle(self):
        angle = 0.7
        self.assertStateClose(
            apply_ry((1.0, 0.0), 0, angle),
            (math.cos(angle / 2), math.sin(angle / 2)),
        )
        self.assertStateClose(
            apply_ry((0.0, 1.0), 0, angle),
            (-math.sin(angle / 2), math.cos(angle / 2)),
        )

    def test_cnot_bit_order_and_reverse_control(self):
        # |q1 q0> = |01> maps to |11> under CNOT(0,1).
        self.assertStateClose(apply_cnot((0, 1, 0, 0), 0, 1), (0, 0, 0, 1))
        self.assertStateClose(apply_cnot((0, 0, 1, 0), 0, 1), (0, 0, 1, 0))
        self.assertStateClose(apply_cnot((0, 0, 1, 0), 1, 0), (0, 0, 0, 1))

    def test_chain_application_order_is_explicit(self):
        state = (0.0, 1.0) + (0.0,) * 6
        ascending = apply_cnot(apply_cnot(state, 0, 1), 1, 2)
        descending = apply_cnot(apply_cnot(state, 1, 2), 0, 1)
        self.assertEqual(ascending[7], 1.0)
        self.assertEqual(descending[3], 1.0)
        self.assertNotEqual(ascending, descending)

    def test_complex_overlap_uses_conjugation(self):
        r = 1 / math.sqrt(2)
        plus_i, minus_i = (r, 1j * r), (r, -1j * r)
        self.assertAlmostEqual(fidelity(plus_i, plus_i), 1.0)
        self.assertAlmostEqual(fidelity(plus_i, minus_i), 0.0)
        self.assertAlmostEqual(reduced_density(plus_i)[0][1].imag, -0.5)

    def test_interleaved_mapping_and_same_axis_reduction(self):
        features = [0.1, 0.2, 0.3, 0.4]
        self.assertEqual(angle_sums(features, 2), (0.4, 0.6000000000000001))
        explicit = zero_state(2)
        for index, feature in enumerate(features):
            explicit = apply_ry(explicit, index % 2, feature)
        explicit = apply_cnot(explicit, 0, 1)
        self.assertStateClose(encode_state(features, 2), explicit)

    def test_one_qubit_fidelity_closed_form(self):
        for a, b in ((0, math.pi), (0, math.pi / 3), (0.3, -0.6)):
            self.assertAlmostEqual(
                fidelity_kernel([a], [b], 1), math.cos((a - b) / 2) ** 2
            )

    def test_single_repetition_analytic_kernel(self):
        a, b = [0.2, -0.4, 0.6, 0.9, -0.1, 0.3], [-0.8, 0.1, 0.5, 0.7, 0.4, -0.6]
        for width in (1, 2, 3, 6):
            self.assertAlmostEqual(fidelity_kernel(a, b, width), r1_analytic_kernel(a, b, width))

    def test_final_common_entangler_cancels_but_internal_one_remains(self):
        a, b = [0.2, 0.8], [-0.3, 0.4]
        full = fidelity_kernel(a, b, 2, 2)
        without_final = fidelity(
            encode_state(a, 2, 2, final_entangler=False),
            encode_state(b, 2, 2, final_entangler=False),
        )
        self.assertAlmostEqual(full, without_final)
        self.assertGreater(abs(full - r1_analytic_kernel(a, b, 2)), 1e-3)

    def test_angle_sum_preserving_perturbation(self):
        a, b = [0.2, 0.8, -0.4, 0.1], [-0.3, 0.4, 0.7, -0.2]
        altered = [a[0] + 0.5, a[1], a[2] - 0.5, a[3]]
        for repetitions in (1, 2, 3):
            self.assertAlmostEqual(
                fidelity_kernel(a, b, 2, repetitions),
                fidelity_kernel(altered, b, 2, repetitions),
            )

    def test_bell_reduction_is_mixed(self):
        bell = apply_cnot(apply_ry(zero_state(2), 0, math.pi / 2), 0, 1)
        self.assertStateClose(bell, (1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)))
        for qubit in (0, 1):
            rho = reduced_density(bell, qubit)
            self.assertAlmostEqual(rho[0][0].real, 0.5)
            self.assertAlmostEqual(rho[1][1].real, 0.5)
            self.assertAlmostEqual(abs(rho[0][1]), 0.0)
            self.assertAlmostEqual(purity(rho), 0.5)
        self.assertAlmostEqual(fidelity(bell, bell), 1.0)
        self.assertAlmostEqual(projected_kernel([math.pi / 2, 0], [math.pi / 2, 0], 2), 0.5)

    def test_density_overlap_cross_states(self):
        rho_zero = reduced_density((1, 0))
        rho_one = reduced_density((0, 1))
        self.assertEqual(density_overlap(rho_zero, rho_one), 0.0)
        self.assertEqual(density_overlap(rho_zero, rho_zero), 1.0)

    def test_gradient_is_nonzero_and_matches_analytic_derivative(self):
        a, b = 0.3, -0.6
        for repetitions in (1, 2):
            gradient = input_gradient(
                lambda x: fidelity_kernel(x, [b], 1, repetitions), [a]
            )[0]
            expected = -repetitions * math.sin(repetitions * (a - b)) / 2
            self.assertGreater(abs(expected), 0.1)
            self.assertAlmostEqual(gradient, expected, places=7)

    def test_directional_derivative_does_not_normalize_direction(self):
        derivative = directional_derivative(lambda x: x[0] ** 2 + 3 * x[1], [2, 5], [2, -4])
        self.assertAlmostEqual(derivative, -4.0, places=7)

    def test_rejects_invalid_inputs(self):
        for bad in (0, -1, True, MAX_DENSE_QUBITS + 1):
            with self.assertRaises(ValueError):
                zero_state(bad)
        with self.assertRaises(ValueError):
            encode_state([0.1, 0.2, 0.3], 2)
        with self.assertRaises(ValueError):
            encode_state([0.1], 1, 0)
        with self.assertRaises(ValueError):
            fidelity((2, 0), (1, 0))
        with self.assertRaises(ValueError):
            apply_cnot(zero_state(2), 0, 0)
        with self.assertRaises(ValueError):
            apply_ry(zero_state(1), 0, float("nan"))
        with self.assertRaises(ValueError):
            directional_derivative(lambda x: x[0], [1], [1], step=0)

    def test_offline_smoke_is_deterministic_and_explicitly_scoped(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            first = run_smoke(path / "first")
            second = run_smoke(path / "second")
            self.assertEqual(first, second)
            self.assertTrue(first["passed"], first)
            self.assertEqual(first["summary"]["checks"], 10)
            self.assertEqual(first["summary"]["failed"], 0)
            self.assertIn("A quantum computational or practical advantage", first["scope"]["claims_not_established"])
            stored = json.loads((path / "first" / "smoke_results.json").read_text())
            self.assertEqual(stored, first)

    def test_smoke_rejects_unrecognized_or_excessive_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            config = path / "bad.json"
            config.write_text('{"widths": [1000]}')
            with self.assertRaises(ValueError):
                run_smoke(path / "results", config)
            config.write_text('{"claim_quantum_advantage": true}')
            with self.assertRaises(ValueError):
                run_smoke(path / "results", config)


if __name__ == "__main__":
    unittest.main()
