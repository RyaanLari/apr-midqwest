"""Check source-only REP-002 recipes and paired inference without accessing protected text."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import math
import os
import random
from pathlib import Path
import statistics
import subprocess
import sys
import types
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer


def blob(ref, name):
    return subprocess.check_output(["git", "show", ref + ":" + name])


def study(root, ref):
    cfg = json.loads(blob(ref, "configs/experiments/rep002_language_l1.json"))
    seeds = cfg["paired_seeds"]
    arms = cfg["arm_order"]
    corpora = cfg["corpus_order"]
    panel = list(product(corpora, seeds, arms))
    assert len(panel) == len(set(panel)) == 165
    tok = root / cfg["teacher"]["relative_model"] / "tokenizer.json"
    assert sha256(tok.read_bytes()).hexdigest() == cfg["teacher"]["tokenizer_sha256"]
    tokenizer = Tokenizer.from_file(str(tok))
    census = {}
    base = cfg["base_config"]
    assert (
        base["epochs"],
        base["context"],
        base["stride"],
        base["batch_rows"],
        base["student_layers"],
        base["student_width"],
    ) == (3, 512, 511, 4, 6, 384)
    plans = json.loads(blob(ref,"workstreams/reproduction/rep002/registered_plans.json"))
    realised = {}
    for corpus, spec in cfg["datasets"].items():
        data = {}
        groups = []
        for lane in ("train", "development"):
            f = root / spec["source"] / spec[lane]
            raw = f.read_bytes()
            assert sha256(raw).hexdigest() == spec[lane + "_sha256"]
            rows = [json.loads(v) for v in raw.splitlines()]
            assert (
                len(rows)
                == len({r["document_id"] for r in rows})
                == spec["physical_" + lane]
            )
            membership = defaultdict(list)
            groups.append(set())
            texts = {}
            for r in rows:
                groups[-1].add(r["source_group"])
                text = unicodedata.normalize(
                    "NFC", r["text"].replace("\r\n", "\n").replace("\r", "\n")
                )
                if text.strip():
                    h = sha256(text.encode()).hexdigest()
                    membership[h].append(r["document_id"])
                    texts[h] = text
            counts = Counter()
            windows = 0
            physical = 0
            lengths = {}
            keys = list(texts)
            for start in range(0, len(keys), 256):
                block = keys[start : start + 256]
                enc = tokenizer.encode_batch(
                    [texts[k] for k in block], add_special_tokens=False
                )
                for k, e in zip(block, enc):
                    lengths[min(membership[k])] = len(e.ids)
                    targets = max(0, len(e.ids) - 1)
                    n = len(membership[k])
                    counts["unique"] += targets
                    physical += targets * n
                    windows += (targets + 510) // 511
            assert (
                len(keys) == spec["unique_" + lane]
                and counts["unique"]
                == spec[("train" if lane == "train" else "development") + "_targets"]
            )
            if lane=="train":
                for locked in plans[corpus]:
                    seed=locked["seed"]; trace=sha256(); total=0; window_count=0
                    for epoch in range(3):
                        order=sorted(lengths)
                        random.Random(f"language-order-v1/{seed}/{epoch}").shuffle(order)
                        for doc in order:
                            length=lengths[doc]
                            for first in range(1,length,511):
                                end=min(length,first+511)
                                start=max(0,end-512)
                                trace.update((json.dumps([epoch,doc,start,end,first],separators=(",",":"),ensure_ascii=False)+"\n").encode())
                                total+=end-first;window_count+=1
                    actual=(trace.hexdigest(),total,window_count,(window_count+3)//4)
                    assert actual==(locked["order_sha256"],locked["owned"],locked["windows"],locked["steps"])
                    realised[f"{corpus}/{seed}"]={"sha":actual[0],"owned":total,"windows":window_count,"steps":actual[3]}
            data[lane] = {
                "physical_docs": len(rows),
                "unique_texts": len(keys),
                "physical_targets": physical,
                "unique_targets": counts["unique"],
                "windows": windows,
            }
        assert groups[0].isdisjoint(groups[1])
        census[corpus] = data
    dose = (
        sum(v["train"]["unique_targets"] for v in census.values())
        * 3
        * len(seeds)
        * len(arms)
    )
    assert dose == 1681614660
    module = types.ModuleType("recipe")
    module.P = cfg
    sys.modules["recipe"] = module
    a = types.ModuleType("rep_review_analysis")
    exec(
        compile(
            blob(ref, "workstreams/reproduction/rep002/analysis.py"),
            "locked analysis",
            "exec",
        ),
        a.__dict__,
    )
    # For t4, if u=x/sqrt(x²+4), F(x)=1/2 + (3u-u³)/4; integrate the Student density explicitly.
    lo, hi = 0.0, 100.0
    pcrit = 1 - 0.05 / (2 * 18)
    for _ in range(80):
        x = (hi + lo) / 2
        u = x / math.sqrt(x * x + 4)
        cdf = 0.5 + (3 * u - u**3) / 4
        if cdf < pcrit:
            lo = x
        else:
            hi = x
    tc = (lo + hi) / 2

    def make(effects):
        return [
            dict(
                corpus=c,
                seed=s,
                arm=b,
                owned_targets=1000,
                owned_key_sha256="synthetic-" + c,
                nll_sum=8000.0
                - (
                    effects[seeds.index(s)] * 1000
                    if b in cfg["analysis"]["primary_references"]
                    else 0
                ),
            )
            for c, s, b in panel
        ]

    cases = {}
    for label, vec, verdict in (
        ("tie", [0.02] * 5, "unresolved"),
        ("plus", [0.020001] * 5, "supported"),
        ("minus", [0.019999] * 5, "benefit below threshold"),
        ("reversed", [-0.2] * 5, "benefit below threshold"),
        ("spread", [0.025, 0.01, -0.02, 0.04, 0.015], "unresolved"),
    ):
        out = a.compare(make(vec))
        assert len(out) == 18
        for row in out:
            assert (
                row["decision"] == verdict
                and row["reference"]
                == cfg["analysis"]["primary_references"][row["method"]]
            )
            m = statistics.mean(vec)
            hw = tc * statistics.stdev(vec) / math.sqrt(5)
            assert (
                abs(row["mean"] - m) < 1e-13
                and max(
                    abs(x - y)
                    for x, y in zip((m - hw, m + hw), row["simultaneous_interval"])
                )
                < 1e-11
            )
        cases[label] = verdict
    mutated = make([0.1] * 5)
    for label, array in (
        ("missing", mutated[1:]),
        ("dup", mutated[:-1] + mutated[:1]),
        ("different_owner", [dict(mutated[0], owned_key_sha256="other")] + mutated[1:]),
    ):
        try:
            a.compare(array)
        except ValueError:
            cases[label] = "rejected"
        else:
            raise AssertionError(label)
    return {
        "realized_schedules":realised,
        "attempted_logical_updates":sum(r["steps"] for r in realised.values())*len(arms),
        "source_ref": ref,
        "train_development_census": census,
        "scientific_fits": len(panel),
        "training_target_exposures": dose,
        "contrasts": 18,
        "independent_df4_critical": tc,
        "statistical_probes": cases,
        "protected_access": False,
        "releases": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("canonical", type=Path)
    p.add_argument("ref")
    q = p.parse_args()
    print(json.dumps(study(q.canonical, q.ref), indent=2))
