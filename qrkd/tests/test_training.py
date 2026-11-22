"""Training regressions for tuple correspondence, resume order and SPEC-002 scoring."""
import math
import random
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "training needs PyTorch")
class TrainingTests(unittest.TestCase):
    def test_batch_order_resume_crosses_next_epoch(self):
        from qrkd.training import BatchOrder

        ids = (12, 5, 18, 22, 41, 64, 17)
        original = BatchOrder(ids, 3, 892)
        original.next()
        state = original.state_dict()
        expected = [original.next() for _ in range(5)]
        resumed = BatchOrder(ids, 3, 892)
        resumed.load_state_dict(state)
        self.assertEqual([resumed.next() for _ in range(5)], expected)

    def test_draw_preserves_distinct_rkd_tuples_and_true_group_keys(self):
        from qrkd import dense
        from qrkd.training import Relations, draw_relations, grouped_image_bank

        config = Relations(2, 4, 8, 8, dense.KernelSpec(4), 2.0, 1.0)
        draw = draw_relations(4, config, random.Random(12345))
        self.assertEqual(set(draw.quantum), {(0, 0), (1, 1), (0, 1), (1, 0)})
        for rows, arity in ((draw.distance, 2), (draw.angle, 3)):
            self.assertEqual(len(set(rows)), len(rows))
            self.assertTrue(all(len(set(row)) == arity for row in rows))
        h = torch.arange(16, dtype=torch.float64).reshape(4, 1, 2, 2).requires_grad_()
        bank = grouped_image_bank(h, [7, 3, 8, 1], dataset="mnist", layer="tap", grid_id="shared", group_size=2)
        self.assertEqual([k.sample_id for k in bank.keys[0].members], ["mnist/train/3", "mnist/train/7"])
        torch.testing.assert_close(bank.values, torch.tensor([[2, 3, 4, 5], [10, 11, 12, 13]], dtype=h.dtype))
        bank.values.sum().backward()
        torch.testing.assert_close(h.grad, torch.full_like(h, 0.5))

    def test_teacher_freeze_clears_stale_supervised_gradients(self):
        from qrkd.training import freeze_teacher

        teacher = torch.nn.Linear(3, 2)
        teacher(torch.ones(1, 3)).sum().backward()
        before = teacher.weight.detach().clone()
        self.assertIsNotNone(teacher.weight.grad)
        freeze_teacher(teacher)
        self.assertFalse(teacher.training)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in teacher.parameters()))
        self.assertTrue(torch.equal(teacher.weight, before))

    def test_language_bridge_uses_frozen_masked_counts(self):
        from qrkd import language_eval as evaluation
        from qrkd.training import evaluate_language_logits

        corpus = evaluation.audit_corpus("unit", "1", [
            evaluation.SourceDocument("a", "a", "validation", "alpha"),
            evaluation.SourceDocument("b", "b", "validation", "beta"),
        ])
        tokenizer = evaluation.TokenizerIdentity("unit-vocab", "1", 2, (("vocab", "0" * 64),), pad_id=0)
        plan = evaluation.make_plan(corpus, "validation", tokenizer,
                                    {"a": [0, 1], "b": [1, 0, 1]}, context_tokens=3, stride=2)
        logits = torch.zeros(2, 3, 2, dtype=torch.float64)
        actual = evaluate_language_logits(plan, [(1, logits[1]), (0, logits[0])], 2)
        self.assertEqual(actual.valid_tokens, 3)
        self.assertAlmostEqual(actual.total_nll, 3 * math.log(2), delta=1e-12)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            evaluate_language_logits(plan, [(0, logits[0]), (0, logits[0])], 2)


if __name__ == "__main__":
    unittest.main()
