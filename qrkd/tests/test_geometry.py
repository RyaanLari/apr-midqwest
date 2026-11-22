"""Geometry regressions for nested tuples, normalization and gradient path."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "geometry requires Torch")
class GeometryTests(unittest.TestCase):
    def test_draw_matches_registered_base_and_has_derangement(self):
        import random
        from qrkd import dense
        from qrkd.geometry import fixed_draw
        from qrkd.training import Relations, draw_relations

        seed = 98137
        baseline = draw_relations(16, Relations(4, 8, 16, 24, dense.KernelSpec(4), 2, 1), random.Random(seed))
        ordered, permuted = fixed_draw(4, seed)
        self.assertEqual(ordered[:8], baseline.quantum)
        self.assertEqual(len(set(ordered)), 16)
        self.assertEqual(set(permuted), {0, 1, 2, 3})
        self.assertTrue(all(a != b for a, b in enumerate(permuted)))

    def test_live_gradient_through_pooling_and_unequal_native_widths(self):
        from qrkd.geometry import Geometry, fixed_draw, relation, variants, vectors

        rng = torch.Generator().manual_seed(475)
        student = torch.rand(16, 4, 4, 4, dtype=torch.float64, generator=rng).requires_grad_()
        teacher = torch.rand(16, 18, 4, 4, dtype=torch.float64, generator=rng).requires_grad_()
        base = Geometry()
        for label in ("base", "pooling", "normalization", "correspondence"):
            geometry = variants(base)[label]
            pairs, permuted = fixed_draw(4, 3141)
            raw, _, _, widths = relation(student, teacher, geometry, pairs, permuted)
            gs, gt = torch.autograd.grad(raw, (student, teacher), allow_unused=True)
            self.assertGreater(float(gs.norm()), 0)
            self.assertIsNone(gt)
            self.assertEqual(len(vectors(student, geometry)), 4)
            self.assertEqual(widths[0] % 4, 0)
            self.assertEqual(widths[1] % 4, 0)


if __name__ == "__main__":
    unittest.main()
