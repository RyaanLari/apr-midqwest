"""Replay the model-independent SPEC-002 review from exact producer Git bytes."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import types
import unicodedata

REF = "9113bbb85df5db1081220b957557a405e6d4fdec"
ROOT = Path(sys.argv[1])
code = subprocess.check_output(["git", "show", REF + ":src/qrkd/language_eval.py"])
module = types.ModuleType("review_spec002_subject")
sys.modules[module.__name__] = module
exec(compile(code, "language_eval.py", "exec"), module.__dict__)
m = module


def counts(prefix):
    seed = sum(j * (token + 2) for j, token in enumerate(prefix, 1))
    return [1 + (seed * (k + 1) + 3 * k * k) % 19 for k in range(5)]


def run_plan():
    tokenizer = m.TokenizerIdentity("review", "one", 5, (("test", "c" * 64),), bos_id=4, eos_id=4, pad_id=4)
    tokens = {"a": [3, 4, 1, 0, 2, 4, 4, 3, 2, 1, 0, 0, 4, 3], "b": [4, 0, 3], "c": [], "d": [1]}
    docs = [m.SourceDocument(k, k, "validation", k) for k in reversed(tokens)]
    corpus = m.audit_corpus("review", "one", docs)
    cases = predictions = 0
    max_error = 0.0
    for context in range(2, 8):
        for stride in range(1, context):
            for pack in (True, False):
                for bos in (True, False):
                    for eos in (True, False):
                        plan = m.make_plan(corpus, "validation", tokenizer, tokens, context_tokens=context,
                                           stride=stride, row_tokens=context * 2 + 1, pack=pack, add_bos=bos, add_eos=eos)
                        oracle = {}
                        for doc, ids in tokens.items():
                            sequence = [4] * bos + ids + [4] * eos
                            for i in range(1, len(sequence)):
                                end = min(len(sequence), context + max(0, (i - context + stride) // stride) * stride)
                                prefix = sequence[max(0, end - context):i]
                                weight = counts(prefix)
                                oracle[(doc, i)] = math.log(sum(weight) / weight[sequence[i]])
                        assert set(plan.expected_targets) == set(oracle)
                        assert len(plan.expected_targets) == len(oracle)
                        scores = []
                        for row in plan.rows:
                            attention = row.attention_allowed()
                            logits = []
                            for q, pos in enumerate(row.position_ids):
                                allowed = [j for j, x in enumerate(attention[q]) if x]
                                expected = [] if row.segment_ids[q] is None else list(range(q - pos, q + 1))
                                assert allowed == expected
                                logits.append([math.log(x) for x in counts([row.input_ids[k] for k in allowed])])
                            scores.extend(m.score_row(row, logits, 5))
                        observed = {score.key: score.nll for score in scores}
                        assert len(scores) == len(observed) and observed.keys() == oracle.keys()
                        summary = m.summarize([scores[::-2], scores[-2::-2], []], reversed(oracle))
                        assert summary.valid_tokens == len(oracle)
                        total = math.fsum(oracle.values())
                        errs = [abs(observed[key] - value) for key, value in oracle.items()]
                        errs.extend((abs(summary.total_nll - total), abs(summary.perplexity - math.exp(total / len(oracle)))))
                        max_error = max(max_error, *errs)
                        predictions += len(oracle)
                        cases += 1
    assert max_error < 1e-12
    return {"plans": cases, "predictions": predictions, "max_absolute_error": max_error}


def read_retention():
    reports = {}
    retained = ROOT / "research/evidence/retained"
    snapshot = (
        "spec-002-l1-known-answers",
        "spec-002-l1-replay",
        "spec002-language-sources-20261122T045242Z",
        "spec002-language-sources-20261122T045445Z",
        "spec002-language-sources-20261122T045645Z",
    )
    for run_id in snapshot:
        index = json.loads((retained / (run_id + ".json")).read_bytes())
        assert index["run_id"] == run_id
        for rel, info in index["files"].items():
            data = (ROOT / index["canonical_directory"] / rel).read_bytes()
            assert len(data) == info["bytes"] and hashlib.sha256(data).hexdigest() == info["sha256"]
        reports[index["run_id"]] = len(index["files"])
    return reports


def check_public():
    prep = ROOT / "artifacts/spec002-language-sources-20261122T045645Z/prepared"
    output = {}
    for corpus in ("wikitext2", "imdb", "ptb"):
        docs = []
        unique, groups = {}, {}
        for part, split in (("train", "train"), ("dev", "validation")):
            seen, src = set(), set()
            with (prep / f"{corpus}-{part}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    doc = m.SourceDocument(**row)
                    assert doc.split == split
                    data = unicodedata.normalize("NFC", doc.text.replace("\r\n", "\n").replace("\r", "\n"))
                    if data.strip():
                        seen.add(hashlib.sha256(data.encode()).hexdigest())
                    src.add(doc.source_group)
                    docs.append(doc)
            unique[split], groups[split] = seen, src
        assert unique["train"].isdisjoint(unique["validation"]) and groups["train"].isdisjoint(groups["validation"])
        result = m.audit_corpus(corpus, "retained", docs)
        for split, seen in unique.items():
            eligible = [d for d in result.eligible if d.split == split]
            assert len(eligible) == len(seen) and {d.text_sha256 for d in eligible} == seen
        output[corpus] = {"input_records": len(docs), "eligible_train": len(unique["train"]),
                          "eligible_validation": len(unique["validation"]), "same_split_duplicates": len(result.duplicate_to_retained),
                          "empty": len(result.empty_documents)}
    return output


def reject_cases():
    documents = [m.SourceDocument("a", "a", "train", "e\u0301\r\nX"), m.SourceDocument("z", "z", "validation", "\u00e9\nX")]
    calls = [lambda: m.audit_corpus("review", "one", documents),
             lambda: m.summarize([[m.TokenLoss(("d", 1), 2)] * 2], [("d", 1), ("d", 2)]),
             lambda: m.summarize([[]], [("d", 1)]),
             lambda: m.summarize([[]], []),
             lambda: m.teacher_normalized_ppl({"a": 4}, {"b": 2})]
    for operation in calls:
        try:
            operation()
        except ValueError:
            continue
        raise AssertionError("invalid input was accepted")
    macro = m.teacher_normalized_ppl({"a": 14, "b": 4, "c": 27}, {"c": 9, "b": 2, "a": 2})
    assert macro == 4
    return {"rejections": len(calls), "three_corpus_macro": macro}


print(json.dumps({"producer": REF, "source_sha256": hashlib.sha256(code).hexdigest(),
                  "coverage": run_plan(), "retained_files": read_retention(),
                  "public": check_public(), "adversarial": reject_cases()}, indent=2))
