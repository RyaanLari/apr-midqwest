"""Targeted regressions for TN-005 kernel and derivative dispatch."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
else:
    from qrkd import dense, truncated_mps as tm


@unittest.skipIf(torch is None, "TN-005 requires optional PyTorch")
class TruncatedMPSChecks(unittest.TestCase):
    def setUp(self):
        self.pairs = torch.tensor([[0, 1], [1, 0], [0, 0]])
        self.spec = tm.KernelSpec(2, 1, "first_wire_hs")
        self.features = torch.tensor([[0.8, 0], [0, 0]], dtype=torch.float64, requires_grad=True)

    def test_cutoff_family_values_and_live_gradient(self):
        approx = tm.pair_values(self.features, self.pairs, self.spec, tm.TruncationSpec(1))
        self.assertEqual(approx.metadata["actual_internal_bonds"], [1])
        torch.testing.assert_close(approx.values, torch.ones_like(approx.values), atol=1e-12, rtol=0)
        gradient = torch.autograd.grad(approx.values.sum(), self.features)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)
        first_cut = approx.metadata["factorization_events"][0]["events"][0]
        self.assertAlmostEqual(first_cut["discarded_relative_weight"], math.sin(0.4)**2)

    def test_cutoff_tie_with_shape_only_exact_option(self):
        features = torch.tensor([[math.pi / 2, 0], [0, 0]], dtype=torch.float64, requires_grad=True)
        cotangent = torch.ones(3, dtype=torch.float64)
        with self.assertRaisesRegex(tm.UnsupportedTruncationGradient, "Schmidt subspace"):
            tm.input_vjp(features, self.pairs, cotangent, self.spec, tm.TruncationSpec(1))
        only = tm.pair_values(features, self.pairs, self.spec, tm.TruncationSpec(1, "forward_only"))
        self.assertFalse(only.values.requires_grad)
        self.assertFalse(only.metadata["gradient_supported_at_input"])
        self.assertTrue(torch.isfinite(only.values).all())

        dense_spec = dense.KernelSpec(2, 1, "first_wire_hs")
        exact = tm.pair_values(features, self.pairs, dense_spec, tm.TruncationSpec(2))
        reference = dense.pair_values(features, self.pairs, dense_spec)
        self.assertEqual(exact.metadata["execution_path"], tm.EXACT_PATH)
        self.assertEqual(exact.metadata["factorization_events"], [])
        torch.testing.assert_close(exact.values, reference.values, atol=1e-12, rtol=0)
        expected = dense.input_vjp(features, self.pairs, cotangent, dense_spec)
        actual = tm.input_vjp(features, self.pairs, cotangent, dense_spec, tm.TruncationSpec(2))
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)

    def test_forward_only_cannot_be_used_as_vjp(self):
        with self.assertRaisesRegex(ValueError, "spectral_vjp"):
            tm.input_vjp(self.features, self.pairs, torch.ones(3), self.spec, tm.TruncationSpec(1, "forward_only"))

    def test_empty_selected_pairs_keep_live_graph(self):
        output = tm.pair_values(self.features, self.pairs[:0], self.spec, tm.TruncationSpec(1))
        self.assertEqual(output.values.shape, (0,))
        actual = torch.autograd.grad(output.values.sum(), self.features)[0]
        self.assertTrue((actual == 0).all())

    def test_truncated_float32_refused_but_shape_only_exact_works(self):
        with self.assertRaisesRegex(ValueError, "CPU float64"):
            tm.pair_values(self.features.float(), self.pairs, self.spec, tm.TruncationSpec(1))
        result = tm.pair_values(self.features.float(), self.pairs, self.spec, tm.TruncationSpec(2))
        self.assertEqual(result.values.dtype, torch.float32)
        self.assertTrue(result.values.requires_grad)


if __name__ == "__main__":
    unittest.main()
