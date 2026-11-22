"""Regression tests for the model-facing SPEC-002 interface."""

import math
from types import SimpleNamespace
import unittest

from qrkd.language_eval import EvaluationPlan, PackedRow

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
else:
    from qrkd.language_model_eval import row_logits, score_plan

    class PrefixModel(torch.nn.Module):
        """A deliberately context-sensitive decoder for adapter checks."""

        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(6, 1)
            self.config = SimpleNamespace(vocab_size=6)
            self.seen = []

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, *, input_ids, attention_mask, position_ids, use_cache, return_dict):
            self.seen.append((input_ids.tolist()[0], position_ids.tolist()[0]))
            index = ((input_ids * attention_mask).cumsum(dim=1) + position_ids) % self.config.vocab_size
            logits = 2 * torch.nn.functional.one_hot(index, self.config.vocab_size).float()
            return SimpleNamespace(logits=logits)


@unittest.skipIf(torch is None, "Model adapter checks require optional PyTorch")
class LanguageModelEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.model = PrefixModel().eval()
        self.row = PackedRow(
            (2, 0, 3, 1, 4, 0, 0),
            (0, 0, 0, 1, 1, None, None),
            (0, 1, 2, 0, 1, 0, 0),
            (None, ("A", 1), ("A", 2), None, ("B", 1), None, None),
        )

    def test_native_segmented_forward_isolated_and_real_zero_token(self):
        logits = row_logits(self.model, self.row)
        self.assertEqual(self.model.seen, [([2, 0, 3], [0, 1, 2]), ([1, 4], [0, 1])])
        self.assertEqual(logits[:5].argmax(dim=-1).tolist(), [2, 3, 1, 1, 0])
        self.assertTrue(torch.equal(logits[5:], torch.zeros_like(logits[5:])))

    def test_score_plan_correct_aggregate(self):
        plan = EvaluationPlan((self.row,), (("A", 1), ("A", 2), ("B", 1)), {})
        result = score_plan(self.model, plan)
        # Exactly one correct high-logit target and two ordinary-logit targets.
        expected = 3 * math.log(math.exp(2) + 5) - 2
        self.assertEqual(result.valid_tokens, 3)
        self.assertAlmostEqual(result.total_nll, expected)
        self.assertAlmostEqual(result.perplexity, math.exp(expected / 3))

    def test_training_mode_refused(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError, r"model\.eval"):
            row_logits(self.model, self.row)

    def test_unknown_mode_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown model evaluation execution"):
            row_logits(self.model, self.row, execution="unexpected")


if __name__ == "__main__":
    unittest.main()
