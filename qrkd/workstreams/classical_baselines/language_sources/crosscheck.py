"""Cross-check the frozen evaluator against the independently enumerated fixture."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys
from types import ModuleType

from sources import file_identity, iter_documents, read_json, write_json


FIXTURE = Path(__file__).with_name("boundary_fixture.json")
DEFAULT_EVALUATOR = "3894f503089a95ff965d90342ddb8caef4eb6ca2"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def frozen_evaluator(ref):
    revision = subprocess.check_output(["git", "rev-parse", "--verify", ref + "^{commit}"], text=True).strip()
    location = f"{revision}:src/qrkd/language_eval.py"
    source = subprocess.check_output(["git", "show", location])
    module = ModuleType("frozen_qrkd_language_eval")
    sys.modules[module.__name__] = module
    exec(compile(source, location, "exec"), module.__dict__)
    return module, revision, sha256(source).hexdigest()


def compare_boundary(evaluator):
    data = read_json(FIXTURE)
    options = data["options"]
    source_documents = [
        evaluator.SourceDocument(doc["id"], f"synthetic:{doc['id']}", "validation", f"Synthetic {doc['id']}")
        for doc in data["documents"]
    ]
    corpus = evaluator.audit_corpus(data["fixture_id"], file_identity(FIXTURE)["sha256"], source_documents)
    identity = evaluator.TokenizerIdentity(
        "synthetic-direct-ids", "1", options["vocabulary_size"],
        ((FIXTURE.name, file_identity(FIXTURE)["sha256"]),), pad_id=options["pad_id"],
    )
    plan = evaluator.make_plan(
        corpus, "validation", identity, {doc["id"]: doc["input_ids"] for doc in data["documents"]},
        **{key: options[key] for key in ("context_tokens", "stride", "row_tokens", "add_bos", "add_eos")},
    )
    require(len(plan.rows) == len(data["packed_rows"]), "Packed row count differs")
    all_expected_targets = []
    scored_rows = []
    for row, expected in zip(plan.rows, data["packed_rows"]):
        require(list(row.input_ids) == expected["input_ids"], "Packed input IDs differ")
        require(list(row.position_ids) == expected["positions"], "Independent per-window positions differ")
        allowed = [[col for col, visible in enumerate(query) if visible] for query in row.attention_allowed()]
        require(allowed == expected["allowed_attention_keys"], "Block-causal attention differs")
        targets = expected["scored_targets"]
        expected_positions = tuple((item["source_index"], item["target_index"]) for item in targets)
        require(row.prediction_indices() == expected_positions, "Next-token shift or score eligibility differs")
        expected_keys = [(item["doc"], item["offset"]) for item in targets]
        require([key for key in row.target_keys if key is not None] == expected_keys, "Target identities differ")
        all_expected_targets.extend(expected_keys)
        vocabulary = options["vocabulary_size"]
        # A non-owner logit row is deliberately invalid to test the mask.
        logits = [[float("nan")] * vocabulary for _ in row.input_ids]
        for item in targets:
            p = 2.0 ** (-item["negative_log2_probability"])
            class_logits = [math.log((1 - p) / (vocabulary - 1))] * vocabulary
            class_logits[item["target_id"]] = math.log(p)
            logits[item["source_index"]] = class_logits
        losses = evaluator.score_row(row, logits, vocabulary)
        require([loss.key for loss in losses] == expected_keys, "Scored identities differ")
        for loss, item in zip(losses, targets):
            expected_nll = item["negative_log2_probability"] * math.log(2)
            require(math.isclose(loss.nll, expected_nll, rel_tol=0, abs_tol=1e-12), "Per-token NLL differs")
        scored_rows.append(losses)
    require(list(plan.expected_targets) == all_expected_targets, "Plan target coverage differs")
    expected = data["answer"]
    require([len(row) for row in scored_rows] == expected["counts_by_packed_row"], "Per-row counters differ")
    summary = evaluator.summarize(reversed(scored_rows), plan.expected_targets)
    total_nll = expected["total_nll_in_ln2_units"] * math.log(2)
    expected_metrics = {
        "valid_tokens": expected["valid_tokens"], "total_nll": total_nll,
        "mean_nll": total_nll / expected["valid_tokens"],
        "perplexity": 2.0 ** (expected["total_nll_in_ln2_units"] / expected["valid_tokens"]),
    }
    observed = asdict(summary)
    require(observed["valid_tokens"] == expected_metrics["valid_tokens"], "Total token count differs")
    for field in ("total_nll", "mean_nll", "perplexity"):
        require(math.isclose(observed[field], expected_metrics[field], rel_tol=0, abs_tol=1e-12),
                f"Token-weighted {field} differs")
    for altered in (scored_rows[:1], [*scored_rows, scored_rows[0]]):
        try:
            evaluator.summarize(altered, plan.expected_targets)
        except ValueError:
            pass
        else:
            raise ValueError("Missing or duplicate score was accepted")
    return {"expected": expected_metrics, "observed": observed, "per_row_valid": [len(row) for row in scored_rows],
            "plan_sha256": plan.manifest["plan_sha256"], "tolerance_absolute": 1e-12}


def verify_offline_documents(artifact):
    manifest = read_json(artifact / "manifest.json")
    require(set(manifest["corpora"]) == {"wikitext2", "ptb", "imdb"}, "Public packet is incomplete")
    result = {}
    for corpus, info in manifest["corpora"].items():
        groups = {}
        for split in ("train", "dev"):
            documents = list(iter_documents(artifact, corpus, split))
            require(len(documents) == info["prepared_splits"][split]["documents"], "Prepared count differs")
            require(len({doc["document_id"] for doc in documents}) == len(documents), "Duplicate identity")
            groups[split] = {doc["source_group"] for doc in documents}
        require(not (groups["train"] & groups["dev"]), "Prepared normalized-content group crossed splits")
        result[corpus] = {split: info["prepared_splits"][split]["documents"] for split in groups}
    return result


def verify_tokenizer(artifact):
    from tokenizers import Tokenizer

    manifest = read_json(artifact / "manifest.json")["tokenizer"]
    path = artifact / "prepared" / manifest["directory"] / "tokenizer.json"
    require(file_identity(path) == manifest["tokenizer_files"]["tokenizer.json"], "Tokenizer hash mismatch")
    tokenizer = Tokenizer.from_file(str(path))
    require(tokenizer.get_vocab_size() == 50_257, "GPT-2 vocabulary mismatch")
    expected = [15_496, 11, 995, 0]
    actual = tokenizer.encode("Hello, world!", add_special_tokens=False).ids
    require(actual == expected, "GPT-2 known-token answer differs")
    digests = {}
    for corpus in ("wikitext2", "ptb", "imdb"):
        digests[corpus] = {}
        for split in ("train", "dev"):
            document = next(iter_documents(artifact, corpus, split))
            encoded = tokenizer.encode(document["text"], add_special_tokens=False).ids
            require(len(encoded) > 1, "Authentic example failed to tokenize")
            digests[corpus][split] = {
                "document_id": document["document_id"], "token_count": len(encoded),
                "token_ids_sha256": sha256(json.dumps(encoded, separators=(",", ":")).encode()).hexdigest(),
            }
    return {"tokenizers": version("tokenizers"), "known_token_ids": expected, "authentic_examples": digests}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator-ref", default=DEFAULT_EVALUATOR)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--check-tokenizer", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    evaluator, revision, source_sha = frozen_evaluator(options.evaluator_ref)
    summary = {
        "analysis_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "fixture": file_identity(FIXTURE), "evaluator_commit": revision, "evaluator_source_sha256": source_sha,
        "boundary_fixture": compare_boundary(evaluator),
    }
    if options.artifact:
        summary["offline_documents"] = verify_offline_documents(options.artifact)
        if options.check_tokenizer:
            summary["tokenizer"] = verify_tokenizer(options.artifact)
    elif options.check_tokenizer:
        parser.error("--check-tokenizer requires --artifact")
    write_json(options.output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
