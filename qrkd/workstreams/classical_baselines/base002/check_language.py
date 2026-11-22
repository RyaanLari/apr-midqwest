"""Independently check the comparative language scorer and print released workload sizes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import torch
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

from qrkd.cli import sha256
from qrkd.comparative_design import digest
from qrkd.comparative_language import development_windows, load_lane, schedule_for
from qrkd.comparative_language_train import evaluate
from qrkd.comparative_vision import read_json
from qrkd.language_eval import SourceDocument, TokenizerIdentity, audit_corpus, make_plan
from qrkd.language_model_eval import score_plan


def independent_scoring_fixture(registration):
    torch.set_num_threads(1)
    torch.manual_seed(1701)
    vocab, pad = 23, 0
    cfg = GPT2Config(vocab_size=vocab, n_positions=16, n_layer=2, n_embd=12, n_head=3,
                     resid_pdrop=0, embd_pdrop=0, attn_pdrop=0, use_cache=False)
    cfg._attn_implementation = "sdpa"
    model = GPT2LMHeadModel(cfg).eval()
    docs = [SourceDocument("a", "g1", "validation", "fixture A"),
            SourceDocument("b", "g2", "validation", "fixture B")]
    audit = audit_corpus("base002-test", "fixture-v1", docs)
    tokenizer = TokenizerIdentity("fixture", "v1", vocab, {"vocab.json": "a" * 64}, pad_id=pad)
    token_ids = {"a": (1, 9, 5, 7, 2, 13, 18, 21, 19), "b": (2, 3, 7, 15, 16, 9)}
    small = {"native_training": {"language": {**registration["native_training"]["language"],
                                               "train_context": 5, "development_stride": 3}}}
    plan = make_plan(audit, "validation", tokenizer, token_ids, context_tokens=5, stride=3, pack=False)
    windows, keys = development_windows(token_ids, small)
    actual = evaluate(model, windows, keys, pad, 128, microbatch_rows=4)
    reference = asdict(score_plan(model, plan))
    error = abs(actual["mean_nll"] - reference["mean_nll"])
    if error > 1e-7 or actual["valid_tokens"] != 13 or tuple(keys) != plan.expected_targets:
        raise ValueError(f"Comparative language scoring failed accepted scorer comparison: {actual}, {reference}")
    return {"reference": reference, "actual": actual, "expected_exact_owners": [list(key) for key in keys],
            "same_token_owners": True, "absolute_mean_nll_error": error, "tolerance": 1e-7}


def released_workload(ledger, model, registration):
    tokenizer_path = model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    train, train_groups, train_manifest = load_lane(ledger, "train", tokenizer, vocab=vocab)
    dev, dev_groups, dev_manifest = load_lane(ledger, "dev", tokenizer, vocab=vocab)
    if set(train) & set(dev) or set(train_groups.values()) & set(dev_groups.values()):
        raise ValueError("Comparative language partitions share identity groups")
    windows, targets = development_windows(dev, registration)
    config = read_json(ROOT / registration["design_path"])
    tapes = {}
    for seed in config["development_seeds"]:
        _, schedule = schedule_for(train, registration, seed)
        tapes[str(seed)] = {k: val for k, val in schedule.items() if k != "scheduled_windows"}
    return {
        "fit_data": {"physical_docs": len(train), "unique_groups": len(set(train_groups.values())),
                     "available_owned_tokens": sum(max(0, len(ids)-1) for ids in train.values()),
                     "sha256": train_manifest["payload_sha256"]},
        "development_data": {"physical_docs": len(dev), "unique_groups": len(set(dev_groups.values())),
                             "owned_tokens": len(targets), "windows": len(windows),
                             "owners_sha256": digest(targets), "sha256": dev_manifest["payload_sha256"]},
        "tapes": tapes, "tokenizer_sha256": sha256(tokenizer_path), "real_development_model_scores": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    registration = read_json(ROOT / "configs/experiments/base002_registration.json")
    print(json.dumps({"public_input_workload": released_workload(args.ledger, args.model, registration),
                      "synthetic_independent_scorer": independent_scoring_fixture(registration)}, indent=2))


if __name__ == "__main__":
    main()
