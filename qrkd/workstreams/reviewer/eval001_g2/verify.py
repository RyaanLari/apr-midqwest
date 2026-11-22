"""Check the corrected six real excerpts, source eligibility and independent prefix logits."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import unicodedata

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.update(
    HF_HUB_OFFLINE="1", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false"
)
import numpy as np
from tokenizers import Tokenizer


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def source_check(art, fixture):
    source = art / "spec002-language-sources-20261122T045645Z/prepared"
    files = {
        "wikitext2": art / "proto001-wikitext-articles-v2/wikitext2.rows.jsonl.gz",
        "ptb": art / "proto001-group-ledger-v1/language/ptb.rows.jsonl.gz",
        "imdb": art / "proto001-imdb-movie-groups-v2/ledger/imdb.rows.jsonl.gz",
    }
    tok = Tokenizer.from_file(str(source / "gpt2-tokenizer/tokenizer.json"))
    assert (
        digest((source / "gpt2-tokenizer/tokenizer.json").read_bytes())
        == fixture["inputs_sha256"]["tokenizer"]
    )
    docs = {}
    old = "imdb:published-train:row16"
    for corpus, f in files.items():
        assert (
            digest(f.read_bytes()) == fixture["inputs_sha256"][corpus + "_group_ledger"]
        )
        with gzip.open(f, "rt", encoding="utf8") as stream:
            groups = {g["id"]: g for g in map(json.loads, stream)}
        cases = [c for c in fixture["cases"] if c["corpus"] == corpus]
        if corpus == "imdb":
            incorrect = groups[old]
            same = [
                g
                for g in groups.values()
                if g["component"] == incorrect["component"] and g["split"] == "train"
            ]
            assert (
                incorrect["lane"] == "excluded_known_overlap"
                and incorrect["provenance"] == ["imdb-title:tt0083189"]
                and same
            )
            with (source / "imdb-dev.jsonl").open(encoding="utf8") as stream:
                dev = {g["document_id"]: g for g in map(json.loads, stream)}
            eligible = sorted(
                (int(i.rsplit("row", 1)[1]), i)
                for i in dev
                if groups[i]["lane"] == "dev"
            )
            assert (
                len(eligible) == 68
                and eligible[0][0] == 4490
                and groups[eligible[0][1]]["provenance"] == ["imdb-title:tt0318974"]
            )
            assert (
                len(
                    tok.encode(
                        dev[eligible[0][1]]["text"], add_special_tokens=False
                    ).ids
                )
                == 349
            )
        for c in cases:
            rawfile = source / (corpus + "-" + c["lane"] + ".jsonl")
            assert (
                digest(rawfile.read_bytes()) == fixture["inputs_sha256"][rawfile.name]
            )
            with rawfile.open(encoding="utf8") as stream:
                row = next(
                    v
                    for v in map(json.loads, stream)
                    if v["document_id"] == c["document_id"]
                )
            text = normalized(row["text"])
            ids = tok.encode(text, add_special_tokens=False).ids
            group = groups[
                c["document_id"]
                if c["parent_article"] is None
                else c["parent_article"]["parent"]
            ]
            assert (
                group["component"] == c["corrected_component"]
                and group["lane"] == c["lane"]
            )
            assert (
                digest(text.encode()) == c["text_sha256"]
                and c["tokens"] == ids[: c["first_tokens"]]
                and len(ids) == c["full_token_count"]
            )
            docs[c["document_id"]] = ids[: c["first_tokens"]]
    assert len({c["corrected_component"] for c in fixture["cases"]}) == 6
    return docs


def expected(cases, docs, lane):
    # End each window at the next stride boundary, truncated to the document end.
    targets = {}
    for c in cases:
        if c["lane"] != lane:
            continue
        doc = c["document_id"]
        tokens = docs[doc]
        prior = 1
        while prior < len(tokens):
            end = min(len(tokens), 12 if prior == 1 else prior + 5)
            start = max(0, end - 12)
            for pos in range(prior, end):
                targets[doc, pos] = (tokens[start:pos], tokens[pos])
            prior = end
    return targets


def nll(logits, index):
    v = logits.astype(np.float64)
    m = v.max()
    return m + math.log(np.exp(v - m).sum()) - v[index]


def check_logits(raw, fixture, docs, model):
    import torch

    results = {}
    modelmax = 0
    for dtype, tol in (("fp64", 1e-9), ("fp32", 2e-4)):
        root = raw / dtype
        for lane in ("train", "dev"):
            record = read(root / (lane + ".json"))
            ex = expected(fixture["cases"], docs, lane)
            seen = set()
            totals = {s: [] for s in ("packed", "segmented")}
            maxlog = 0
            maxloss = 0
            mats = {}
            for row in record["rows"]:
                r = row["row"]
                masks = np.asarray(row["allowed"], dtype=bool)
                for i, seg in enumerate(row["segment_ids"]):
                    if seg is not None:
                        assert masks[i].tolist() == [
                            j <= i and q == seg
                            for j, q in enumerate(row["segment_ids"])
                        ]
                for mode in totals:
                    a = np.load(root / f"{lane}.row{r}.{mode}.npy", mmap_mode="r")
                    mats[r, mode] = a
                    assert a.shape == (39, 50257)
                for j, seg in enumerate(row["segment_ids"]):
                    if seg is None:
                        assert not np.any(mats[r, "packed"][j])
                    else:
                        maxlog = max(
                            maxlog,
                            float(
                                abs(
                                    mats[r, "packed"][j] - mats[r, "segmented"][j]
                                ).max()
                            ),
                        )
                    key = row["target_keys"][j]
                    if key is None:
                        continue
                    key = tuple(key)
                    ctx, token = ex[key]
                    assert key not in seen
                    seen.add(key)
                    start = j - len(ctx)
                    assert (
                        start >= 0
                        and row["input_ids"][start:j] == ctx
                        and row["input_ids"][j] == token
                    )
                    assert row["position_ids"][start:j] == list(
                        range(len(ctx))
                    ) and row["segment_ids"][start : j + 1] == [seg] * (len(ctx) + 1)
                    for mode in totals:
                        totals[mode].append(nll(mats[r, mode][j - 1], token))
                    maxloss = max(
                        maxloss, abs(totals["packed"][-1] - totals["segmented"][-1])
                    )
                    if model is not None and dtype == "fp64":
                        # A new public stock-model call per owned predictor prefix explicitly forbids future or neighboring tokens.
                        with torch.inference_mode():
                            live = (
                                model(torch.tensor([ctx]), use_cache=False)
                                .logits[0, -1]
                                .numpy()
                            )
                        modelmax = max(
                            modelmax,
                            float(np.max(abs(live - mats[r, "packed"][j - 1]))),
                        )
            assert seen == set(ex) and len(seen) == (54 if lane == "train" else 39)
            assert (maxlog <= tol) == (dtype == "fp64") and maxloss < tol
            for mode, ls in totals.items():
                metric = record["summaries"][mode]
                assert (
                    metric["valid_tokens"] == len(ls)
                    and abs(math.fsum(ls) - metric["total_nll"]) < 1e-9
                )
                assert abs(math.exp(math.fsum(ls) / len(ls)) - metric["ppl"]) < 1e-9
            # Rebuild both positive and negative intervention tensors losslessly and verify all recorded maxima.
            aux = raw / "auxiliary" / dtype
            values = {}
            for e in read(aux / "inventory.json")["arrays"]:
                if not e["base"].startswith(lane + "."):
                    continue
                parent = np.load(root / e["base"], mmap_mode="r")
                word = "u" + str(parent.dtype.itemsize)
                with np.load(aux / e["delta"]) as bits:
                    back = (parent.view(word) ^ bits["xor"]).view(parent.dtype)
                assert digest(back.tobytes()) == e["tensor_sha256"]
                if ".stock." not in e["delta"]:
                    values[e["delta"].split(".")[1]] = back
            mut = record["mutations"]
            ri = mut["packed_row"]
            rp = mut["padding_row"]
            base = mats[ri, "packed"]
            pad = mats[rp, "packed"]
            right = mut["right_indices"]
            padids = mut["pad_indices"]
            checks = {
                "neighbor": (values["neighbor"], base, right),
                "future": (values["future"], base, right[:-1]),
                "changed_own": (values["future"], base, right[-1:]),
                "pads": (
                    values["pads"],
                    pad,
                    [i for i in range(39) if i not in padids],
                ),
                "wrong_neighbor": (values["wrong_neighbor"], values["wrong"], right),
            }
            deltas = {
                k: float(abs(a[ix] - b[ix]).max()) for k, (a, b, ix) in checks.items()
            }
            assert all(
                abs(v - mut["deltas"][k]["max"]) < 1e-9 for k, v in deltas.items()
            )
            assert (
                min(deltas["changed_own"], deltas["wrong_neighbor"]) >= 0.001
                and max(deltas[k] for k in ("neighbor", "future", "pads")) <= tol
            )
            assert np.count_nonzero(values["pads"][padids]) == 0
            row = record["rows"][ri]
            bad = max(
                abs(
                    nll(values["wrong"][j - 1], row["input_ids"][j])
                    - nll(base[j - 1], row["input_ids"][j])
                )
                for j in right
                if row["target_keys"][j] is not None
            )
            assert bad >= 0.001 and abs(bad - mut["wrong_mask_nll_max"]) < 1e-10
            results[dtype + "/" + lane] = {
                "n": len(seen),
                "packed_nll": math.fsum(totals["packed"]),
                "max_logit": maxlog,
                "max_target_nll": maxloss,
                "bad_mask_max_target_nll": bad,
                "neighbor": deltas["neighbor"],
                "future": deltas["future"],
                "pad": deltas["pads"],
            }
    assert model is None or modelmax < 1e-9
    return {
        "cases": results,
        "independent_live_prefix_forwards": 93 if model is not None else 0,
        "max_fp64_live_prefix_logit_error": modelmax,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("art", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("--archive-only", action="store_true")
    a = p.parse_args()
    fixture = json.loads(
        subprocess.check_output(
            [
                "git",
                "show",
                "6e03657:workstreams/tensor_networks/eval001_g2/fixture.json",
            ]
        )
    )
    docs = source_check(a.art, fixture)
    model = None
    if not a.archive_only:
        import torch, transformers

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        modeldir = a.art / "spec002-gpt2-checkpoint-20261122T050508Z/model"
        assert (
            digest((modeldir / "model.safetensors").read_bytes())
            == "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
        )
        assert transformers.__version__ == "4.51.3"
        model = transformers.GPT2LMHeadModel.from_pretrained(
            modeldir,
            local_files_only=True,
            torch_dtype=torch.float64,
            attn_implementation="eager",
            use_safetensors=True,
        ).eval()
    print(json.dumps(check_logits(a.raw, fixture, docs, model), indent=2))
