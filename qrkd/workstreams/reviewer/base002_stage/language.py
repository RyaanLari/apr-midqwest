"""Independently rescore frozen WikiText development windows and quantify legacy IMDb scope."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.update(
    HF_HUB_OFFLINE="1", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false"
)
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def study(can, weights):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    art = can / "artifacts"
    raw = art / "base002-language-scoring-20261122"
    packet = read(raw / "real-checkpoint-pair.json")
    sel = packet["selection"]
    source = art / "proto001-wikitext-articles-v2/wikitext2.dev.jsonl"
    assert sha(source) == sel["lane_source_sha256"]
    docs = {
        o["document_id"]: o for o in map(json.loads, source.read_bytes().splitlines())
    }
    tok = Tokenizer.from_file(
        str(art / "spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json")
    )
    salt = "BASE002-EVAL-D1-cpu-scoped-audit-v1"
    encode = lambda v: json.dumps(
        v, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    rank = sorted(
        docs,
        key=lambda i: hashlib.sha256(encode([salt, docs[i]["source_group"]])).digest(),
    )
    assert rank[:3] == [o["documents"][0]["document_id"] for o in sel["documents"]]
    plans = {}
    slices = set()
    all_owned = []
    for idx, name in enumerate(rank[:3]):
        tokens = tok.encode(docs[name]["text"], add_special_tokens=False).ids
        ends = list(range(128, len(tokens), 64)) + [len(tokens)]
        triplets = [
            (max(0, end - 128), end, 1 if n == 0 else ends[n - 1])
            for n, end in enumerate(ends)
        ]
        if idx == 2:
            triplets = [triplets[-1], triplets[0]]
            assert [list(v) for v in triplets] == sel["documents"][2]["documents"][0][
                "windows"
            ]
        slices.add((name, triplets[0]))
        slices.add((name, triplets[-1]))
        for t in triplets:
            a, b, own = t
            plans[name, t] = tokens
            all_owned.extend((name, k) for k in range(own, b))
    assert len(plans) == 91 and len(all_owned) == len(set(all_owned)) == 5944
    results = {}
    paired_tape = None
    for entry in packet["paired"]:
        job = weights / entry["job_id"]
        cp = job / "student.latest.pt"
        term = read(job / "receipt.json")
        assert (
            sha(job / "receipt.json") == entry["gpu_receipt_sha256"]
            and sha(cp) == entry["checkpoint"]["archive_sha256"]
        )
        assert (
            term["steps"] == 127
            and term["owned_train_tokens"] == 32812
            and term["status"] == "complete"
        )
        paired_tape = paired_tape or term["schedule_sha256"]
        assert paired_tape == term["schedule_sha256"]
        d = torch.load(cp, map_location="cpu", weights_only=True)
        assert d["step"] == 127
        cfg = GPT2Config.from_dict(d["identity"]["architecture"])
        cfg._attn_implementation = "eager"
        model = GPT2LMHeadModel(cfg).eval()
        model.load_state_dict(d["student"])
        assert cfg.n_layer == 6 and cfg.n_embd == 384 and cfg.vocab_size == 50257
        scores = {}
        maxmean = 0.0
        wrong = 0
        recorded = {
            (v["document_id"], tuple(v["window"])): v
            for v in entry["batched"]["windows"]
        }
        assert set(recorded) == set(plans)
        for name, t in sorted(slices):
            start, end, first = t
            tokens = plans[name, t]
            row = torch.tensor([tokens[start:end]])
            with torch.inference_mode():
                logits = (
                    model(row, use_cache=False)
                    .logits[0, first - start - 1 : end - start - 1]
                    .double()
                )
            labels = torch.tensor(tokens[first:end])
            z = torch.logsumexp(logits, 1)
            l = z - logits.gather(1, labels[:, None]).squeeze(1)
            own = recorded[name, t]
            assert own["owned_tokens"] == len(l)
            err = abs(float(l.mean()) - own["nll_sum"] / len(l))
            assert err < 2e-5
            maxmean = max(maxmean, err)
            incorrect = float(
                (z - logits.gather(1, labels.roll(1)[:, None]).squeeze(1)).mean()
            )
            assert abs(incorrect - float(l.mean())) > 1e-5
            wrong += 1
            scores[name + "/" + str(t)] = float(l.sum())
        mapped = {v["id"]: v for v in term["development"]["documents"]}
        docsums = {}
        for name in rank[:2]:
            rawsum = math.fsum(
                v["nll_sum"] for (doc, _), v in recorded.items() if doc == name
            )
            nt = math.fsum(
                v["owned_tokens"] for (doc, _), v in recorded.items() if doc == name
            )
            assert nt == mapped[name]["owned_targets"]
            docsums[name] = abs(rawsum - mapped[name]["nll_sum"]) / nt
        assert (
            sum(mapped[name]["owned_targets"] for name in rank[:2]) == 5813
            and max(docsums.values()) < 5e-5
        )
        results[entry["job_id"]] = {
            "eager_windows": len(scores),
            "independent_scored_targets": sum(
                recorded[x]["owned_tokens"] for x in slices
            ),
            "owning_window_scores": scores,
            "max_mean_nll_difference": maxmean,
            "rolled_label_faults": wrong,
            "all_window_gpu_doc_delta": docsums,
            "applied_updates": term["applied_updates"],
            "total_dev_owners": term["development"]["valid_tokens"],
        }
        del model, d
    legacy = read(art / "proto001-group-ledger-v1/language/imdb.selected.json")
    g2 = art / "proto001-imdb-movie-groups-v2/ledger"
    modern = read(g2 / "imdb.selected.json")
    with gzip.open(g2 / "imdb.rows.jsonl.gz", "rt", encoding="utf8") as f:
        assignments = {v["id"]: v for v in map(json.loads, f)}
    example = read(raw / "three-language-release-adapters.json")["adapters"]["imdb"][
        "example_document_ids"
    ][0]
    defect = {
        "old_example": example,
        "old_example_new_lane": assignments[example]["lane"],
        "old_dev_excluded": sum(
            assignments[v]["lane"] == "excluded_known_overlap" for v in legacy["dev"]
        ),
        "common_selected_train_rows": len(set(legacy["train"]) & set(modern["train"])),
        "common_selected_dev_rows": len(set(legacy["dev"]) & set(modern["dev"])),
    }
    assert (
        defect["old_dev_excluded"] == 31
        and defect["old_example_new_lane"] == "excluded_known_overlap"
    )
    return {
        "wikitext": results,
        "owned_tokens": len(all_owned),
        "old_imdb_adapter": defect,
        "protected_access": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("canonical", type=Path)
    p.add_argument("checkpoint_parent", type=Path)
    args = p.parse_args()
    print(json.dumps(study(args.canonical, args.checkpoint_parent), indent=2))
