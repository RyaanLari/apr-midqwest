"""Independent synthetic checks for lane separation and sparse causal scoring."""

from copy import deepcopy
from dataclasses import replace
import json
import math
import statistics
from types import SimpleNamespace

from run import HERE, bind_cpu, read_json

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from qrkd.comparative_design import digest
from release import SourceRecord, _check_group_separation, load_sources
from scorer import compare_oracle, make_scoring_plan, score_batched, score_oracle


class NumericTokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise ValueError("Unexpected special token")
        return SimpleNamespace(ids=[int(item) for item in text.split()])


def rejected(fn, expected):
    try:
        fn()
    except ValueError as error:
        if expected in str(error):
            return True
        raise
    raise AssertionError(f"Negative control unexpectedly passed: {expected}")


def main():
    cfg = read_json(HERE / "protocol.json")
    runtime = bind_cpu(cfg["device"]["os_logical_cpu"])
    recipe = {**cfg["window_recipe"], "context": 5, "stride": 3}
    tokens = NumericTokenizer()
    docs = {
        "a": SourceRecord("a", "g1", "1 2 3 4 5 6 7 8 9"),
        "b": SourceRecord("b", "g2", "17 2 10 3"),
    }
    scope = [{"source_group": "g2", "documents": [{"document_id": "b", "windows": "all"}]},
             {"source_group": "g1", "documents": [{"document_id": "a", "windows": [[4, 9, 8], [0, 5, 1]]}]}]

    def make(request):
        return make_scoring_plan(docs, tokens, request, recipe, vocabulary_size=23)

    plan = make(scope)
    owners = (("b", 1), ("b", 2), ("b", 3), ("a", 8), ("a", 1), ("a", 2), ("a", 3), ("a", 4))
    if plan.owners != owners:
        raise AssertionError("Reordered sparse owner fixture differs from the arithmetic witness")
    torch.manual_seed(7042)
    config = GPT2Config(vocab_size=23, n_positions=8, n_embd=16, n_head=4, n_layer=2,
                        bos_token_id=0, eos_token_id=0, use_cache=False)
    config._attn_implementation = "sdpa"
    model = GPT2LMHeadModel(config).eval()
    cpu = score_batched(model, plan, pad=0, head_tile=4, batch_rows=3)
    reference = score_oracle(model, plan, recipe)
    compared = compare_oracle(cpu, reference, cfg["thresholds"])
    if not compared["passes"]:
        raise AssertionError("CPU and isolated-oracle synthetic comparison failed")
    alt = make(list(reversed(scope)))
    permuted = score_batched(model, alt, pad=0, head_tile=4, batch_rows=3)[0]
    if (digest(alt.owners) == digest(plan.owners) or set(alt.owners) != set(plan.owners)
            or abs(permuted["mean_nll"] - cpu[0]["mean_nll"]) > 2e-5):
        raise AssertionError("Pure allowed input permutation changed selection membership or scoring")
    (first, second) = cpu[0]["documents"]
    wrong = math.exp(statistics.mean((first["mean_nll"], second["mean_nll"])))
    valid_ppl = cpu[0]["perplexity"]
    if abs(wrong - valid_ppl) <= 1e-5:
        raise AssertionError("Unequal target-count fixture does not discriminate macro PPL")
    docs["c"] = SourceRecord("c", "g3", "19")
    zero_rows = make(scope + [{"source_group": "g3", "documents": [{"document_id": "c", "windows": "all"}]}])
    zero_metrics = score_batched(model, zero_rows, pad=0, head_tile=4, batch_rows=3)[0]
    if (zero_metrics["valid_tokens"] != len(owners) or zero_metrics["mean_nll"] != cpu[0]["mean_nll"]
            or zero_metrics["documents"][-1] != {
                "document_id": "c", "owned_tokens": 0, "nll_sum": 0.0, "mean_nll": None}):
        raise AssertionError("A legitimate zero-owner document must retain identity with zero score weight")
    del docs["c"]
    missing = deepcopy(scope)
    missing[1]["documents"][0]["document_id"] = "missing"
    repeated_window = deepcopy(scope)
    repeated_window[1]["documents"][0]["windows"].append([4, 9, 8])
    misowned = deepcopy(scope)
    misowned[1]["documents"][0]["windows"][0] = [4, 9, 7]
    swapped_input = list(plan.windows)
    swapped_input[1] = replace(swapped_input[1], ids=(11, *swapped_input[1].ids[1:]))
    same_group = {"c": SourceRecord("c", "g1", "10 11")}
    same_id = {"a": SourceRecord("a", "unused", "10 12")}
    same_content = {"c": SourceRecord("c", "different", docs["a"].text)}
    checks = {
        "repeated_group": rejected(lambda: make(scope + [scope[0]]), "duplicate"),
        "missing_document": rejected(lambda: make(missing), "enumerate"),
        "duplicate_causal_window": rejected(lambda: make(repeated_window), "duplicated"),
        "overclaimed_target": rejected(lambda: make(misowned), "overlapping"),
        "independent_window_identity": rejected(
            lambda: score_oracle(model, replace(plan, windows=tuple(swapped_input)), recipe), "reconstruction"),
        "cross_lane_group_overlap": rejected(lambda: _check_group_separation(docs, same_group), "overlap"),
        "cross_lane_id_overlap": rejected(lambda: _check_group_separation(docs, same_id), "overlap"),
        "cross_lane_exact_content_overlap": rejected(lambda: _check_group_separation(docs, same_content), "overlap"),
        "protected_lane_fails_before_source_read": rejected(lambda: load_sources(None, None, "core"), "only"),
    }
    print(json.dumps({"runtime": runtime, "exact_ordered_owners": owners, "parity": compared,
                      "negative_controls": checks, "zero_owner_document_identity_retained": True, "correct_token_weighted_perplexity": valid_ppl,
                      "incorrect_equal_document_weight_perplexity": wrong}, indent=2))


if __name__ == "__main__":
    main()
