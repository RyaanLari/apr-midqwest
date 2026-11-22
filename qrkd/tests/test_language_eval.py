"""Model-free known answers for SPEC-002-v1."""
from dataclasses import asdict
import hashlib
import math
import unittest

from qrkd.language_eval import (
    SourceDocument, TokenizerIdentity, assign_split, audit_corpus, make_plan,
    score_row, summarize, teacher_normalized_ppl,
)


TOY_VOCAB = b'{"alpha":0,"beta":1}\n'
TOY_TOKENIZER = TokenizerIdentity(
    "fixture-two-symbol", "v1", 2,
    (("toy_vocab.json", hashlib.sha256(TOY_VOCAB).hexdigest()),),
    bos_id=0, eos_id=1, pad_id=0,
)
BAD = (math.nan, math.nan)
L3 = math.log(3)


def _plan(tokens, *, context, stride, width=None, **special):
    docs = [SourceDocument(doc_id, doc_id, "test", f"Source {doc_id}") for doc_id in tokens]
    corpus = audit_corpus("fixture-language", "v1", docs)
    return make_plan(
        corpus, "test", TOY_TOKENIZER, tokens, context_tokens=context, stride=stride, row_tokens=width, **special,
    )


def _uneven_batches():
    plan = _plan({"a": (0, 1), "b": (1, 0, 1, 0)}, context=4, stride=2)
    logits = (((0, 0), BAD, BAD, BAD), ((0, L3), (L3, 0), (0, L3), BAD))
    rows = [score_row(row, scores, 2) for row, scores in zip(plan.rows, logits)]
    return plan, rows


def _packed():
    plan = _plan({"a": (0, 1), "b": (1, 0, 1, 0)}, context=4, stride=2, width=8)
    logits = ((0, 0), BAD, (0, L3), (L3, 0), (0, L3), BAD, BAD, BAD)
    return plan, score_row(plan.rows[0], logits, 2)


def diagnostic_results():
    """Replayable result payload after assertions have passed."""
    uneven, batches = _uneven_batches()
    packed, packed_losses = _packed()
    row = packed.rows[0]
    stride = _plan({"long": (0, 1, 0, 1, 0, 1, 0, 1, 0)}, context=4, stride=2, width=10)
    return {
        "dataset_and_tokenizer": uneven.manifest,
        "uneven_batch_token_nll": [[asdict(item) for item in batch] for batch in batches],
        "uneven_batch_summary": asdict(summarize(batches, uneven.expected_targets)),
        "packed_summary": asdict(summarize([packed_losses], packed.expected_targets)),
        "packed_row": asdict(row),
        "packed_attention": row.attention_allowed(),
        "stride_target_keys": stride.expected_targets,
        "stride_rows": [asdict(item) for item in stride.rows],
        "paper_style_macro_fixture": teacher_normalized_ppl({"one": 4, "two": 18}, {"one": 2, "two": 6}),
    }


class LanguageEvaluationTests(unittest.TestCase):
    def test_single_next_token_shift(self):
        plan = _plan({"a": (0, 1, 0)}, context=3, stride=2)
        logits = ((L3, 0), (0, L3), BAD)
        row = plan.rows[0]
        self.assertEqual(row.prediction_indices(), ((0, 1), (1, 2)))
        losses = score_row(row, logits, 2)
        self.assertEqual(tuple(loss.key for loss in losses), (("a", 1), ("a", 2)))
        for loss in losses:
            self.assertAlmostEqual(loss.nll, math.log(4), delta=1e-12)
            self.assertGreater(abs(loss.nll - math.log(4 / 3)), 0.1)
        with self.assertRaisesRegex(ValueError, "Unshifted"):
            score_row(row, logits[:-1], 2)

    def test_packed_boundary_padding_and_segment_positions(self):
        plan, packed_losses = _packed()
        row = plan.rows[0]
        self.assertEqual(row.input_ids, (0, 1, 1, 0, 1, 0, 0, 0))
        self.assertEqual(row.segment_ids, (0, 0, 1, 1, 1, 1, None, None))
        self.assertEqual(row.position_ids, (0, 1, 0, 1, 2, 3, 0, 0))
        self.assertEqual(row.prediction_indices(), ((0, 1), (2, 3), (3, 4), (4, 5)))
        for index, expected_visible in enumerate(((0,), (0, 1), (2,), (2, 3), (2, 3, 4), (2, 3, 4, 5), (), ())):
            self.assertEqual(tuple(i for i, visible in enumerate(row.attention_allowed()[index]) if visible), expected_visible)
        self.assertEqual(tuple(loss.key for loss in packed_losses), plan.expected_targets)

    def test_unpacked_fallback_owns_the_same_targets(self):
        tokens = {"a": (0, 1), "b": (1, 0, 1, 0)}
        packed = _plan(tokens, context=4, stride=2, width=8)
        unpacked = _plan(tokens, context=4, stride=2, width=8, pack=False)
        self.assertEqual(len(packed.rows), 1)
        self.assertEqual(len(unpacked.rows), 2)
        self.assertEqual(packed.expected_targets, unpacked.expected_targets)
        self.assertTrue(all(set(row.segment_ids) == {0, None} for row in unpacked.rows))
        self.assertFalse(unpacked.manifest["pack"])

    def test_packed_attention_with_context_sensitive_fake_model(self):
        # The second segment responds to any visible token «1». Document a
        # is changed while document b and its isolated prefix are identical.
        def p_second(tokens, *, leaky):
            plan = _plan(tokens, context=2, stride=1, width=4)
            row = plan.rows[0]
            allowed = row.attention_allowed()
            logits = []
            for query, mask in enumerate(allowed):
                visible = [
                    token for key, token in enumerate(row.input_ids)
                    if (key <= query if leaky else mask[key])
                ]
                logits.append((L3, 0) if 1 in visible else (0, 0))
            loss = score_row(row, logits, 2)[1]
            self.assertEqual(loss.key, ("b", 1))
            return math.exp(-loss.nll)

        original = {"a": (0, 1), "b": (0, 1)}
        perturbed = {"a": (0, 0), "b": (0, 1)}
        self.assertAlmostEqual(p_second(original, leaky=False), 0.5, delta=1e-12)
        self.assertAlmostEqual(p_second(perturbed, leaky=False), 0.5, delta=1e-12)
        self.assertAlmostEqual(p_second(original, leaky=True), 0.25, delta=1e-12)
        self.assertAlmostEqual(p_second(perturbed, leaky=True), 0.5, delta=1e-12)

    def test_overlap_tail_owners_and_same_document_segment_isolation(self):
        plan = _plan({"a": tuple([0, 1] * 4 + [0])}, context=4, stride=2, width=10)
        observed = []
        contexts = []
        for row in plan.rows:
            for predictor, target in row.prediction_indices():
                key = row.target_keys[target]
                visible = sum(row.attention_allowed()[predictor])
                observed.append(key)
                contexts.append(visible)
        self.assertEqual(observed, [("a", i) for i in range(1, 9)])
        self.assertEqual(contexts, [1, 2, 3, 2, 3, 2, 3, 3])
        self.assertEqual(plan.rows[0].segment_ids, (0, 0, 0, 0, 1, 1, 1, 1, None, None))

    def test_overlap_coverage_across_legal_strides(self):
        for size in range(0, 18):
            for context in range(2, 7):
                for stride in range(1, context):
                    plan = _plan({"a": (0,) * size}, context=context, stride=stride, width=2 * context)
                    owned = tuple(key for row in plan.rows for key in row.target_keys if key is not None)
                    self.assertEqual(owned, tuple(("a", index) for index in range(1, size)))
                    self.assertEqual(plan.expected_targets, owned)
        with self.assertRaisesRegex(ValueError, "Stride"):
            _plan({"a": (0, 1, 0)}, context=2, stride=2)

    def test_uneven_batches_and_non_arithmetic_ppl(self):
        plan, batches = _uneven_batches()
        self.assertEqual([len(batch) for batch in batches], [1, 3])
        outcome = summarize([batches[0], [], batches[1]], plan.expected_targets)
        self.assertEqual(outcome.valid_tokens, 4)
        self.assertAlmostEqual(outcome.total_nll, math.log(128), delta=1e-12)
        self.assertAlmostEqual(outcome.mean_nll, math.log(128) / 4, delta=1e-12)
        self.assertAlmostEqual(outcome.perplexity, 128 ** 0.25, delta=1e-12)
        self.assertGreater(abs(outcome.perplexity - (2 + 4) / 2), 0.1)
        packed, losses = _packed()
        self.assertEqual(outcome, summarize([losses], packed.expected_targets))

    def test_target_coverage_rejects_duplicates_missing_out_of_scope_and_empty(self):
        plan, batches = _uneven_batches()
        for candidate, keys, diagnostic in (
            ([batches[0], *batches], plan.expected_targets, "Duplicate or out-of-scope"),
            ([batches[0]], plan.expected_targets, "Missing"),
            (batches, plan.expected_targets[1:], "Duplicate or out-of-scope"),
            (batches, plan.expected_targets + plan.expected_targets[:1], "Duplicate expected"),
            ([[]], (), "zero valid tokens"),
        ):
            with self.subTest(diagnostic=diagnostic):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    summarize(candidate, keys)

    def test_special_ids_are_explicit_and_pad_alias_is_position_based(self):
        plan = _plan({"a": (1,), "b": (0,)}, context=4, stride=1, width=8, add_bos=True, add_eos=True)
        self.assertEqual(plan.rows[0].input_ids, (0, 1, 1, 0, 0, 1, 0, 0))
        self.assertEqual(plan.rows[0].segment_ids, (0, 0, 0, 1, 1, 1, None, None))
        self.assertEqual(plan.expected_targets, (("a", 1), ("a", 2), ("b", 1), ("b", 2)))
        self.assertEqual(plan.manifest["tokenizer"]["files_sha256"]["toy_vocab.json"], hashlib.sha256(TOY_VOCAB).hexdigest())

    def test_split_and_duplicate_audit_deterministic_and_fail_closed(self):
        docs = [
            SourceDocument("b", "b", "validation", "Cafe\u0301\r\nworld"),
            SourceDocument("a", "a", "validation", "Café\nworld"),
            SourceDocument("empty", "empty", "validation", "   "),
            SourceDocument("t", "train-source", "train", "Train only"),
        ]
        corpus = audit_corpus("fixture", "r1", docs)
        self.assertEqual(corpus, audit_corpus("fixture", "r1", reversed(docs)))
        self.assertEqual(corpus.duplicate_to_retained, (("b", "a"),))
        self.assertEqual(corpus.empty_documents, ("empty",))
        plans = make_plan(corpus, "validation", TOY_TOKENIZER, {"a": (0, 1)}, context_tokens=2, stride=1)
        self.assertEqual(plans.expected_targets, (("a", 1),))
        with self.assertRaisesRegex(ValueError, "exactly match"):
            make_plan(corpus, "validation", TOY_TOKENIZER, {"a": (0, 1), "t": (1, 0)}, context_tokens=2, stride=1)
        with self.assertRaisesRegex(ValueError, "Exact duplicate crosses splits"):
            audit_corpus("fixture", "r1", docs + [SourceDocument("x", "x", "test", "Café\nworld")])
        with self.assertRaisesRegex(ValueError, "Source group crosses splits"):
            audit_corpus("fixture", "r1", docs + [SourceDocument("x", "train-source", "test", "Different text")])
        with self.assertRaisesRegex(ValueError, "duplicate document ID"):
            audit_corpus("fixture", "r1", docs + [docs[0]])

    def test_hash_split_known_bucket_for_registered_group(self):
        expected_bytes = b'["spec-002-fixture","source-group"]'
        expected = int.from_bytes(hashlib.sha256(expected_bytes).digest(), "big") * 10_000 // (2 ** 256)
        self.assertEqual(
            assign_split("source-group", "spec-002-fixture", train_bps=expected, validation_bps=1), "validation"
        )
        self.assertEqual(
            assign_split("source-group", "spec-002-fixture", train_bps=expected + 1, validation_bps=0), "train"
        )
        self.assertEqual(
            assign_split("source-group", "spec-002-fixture", train_bps=expected, validation_bps=0), "test"
        )

    def test_stable_logits_and_invalid_scored_values(self):
        plan = _plan({"a": (0, 1)}, context=2, stride=1)
        row = plan.rows[0]
        losses = score_row(row, ((1000, 1000), BAD), 2)
        self.assertAlmostEqual(losses[0].nll, math.log(2), delta=1e-12)
        with self.assertRaisesRegex(ValueError, "finite"):
            score_row(row, (BAD, BAD), 2)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            score_row(row, ((0, 0, 0), BAD), 2)

    def test_teacher_normalization_is_separate_macro_over_corpora(self):
        self.assertEqual(teacher_normalized_ppl({"one": 4, "two": 18}, {"one": 2, "two": 6}), 2.5)
        with self.assertRaisesRegex(ValueError, "same nonempty"):
            teacher_normalized_ppl({"one": 4}, {"other": 2})


if __name__ == "__main__":
    unittest.main()
