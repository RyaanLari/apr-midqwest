"""Read native W2-LU1 terminal article sufficient statistics without loading a model."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import subprocess

import numpy as np


PLAN = "be9e3e7bb478508105004bebd9d4c43ba09d2c9d:workstreams/experiments/language_utility/compiled-plan.json"
GATE = "be9e3e7bb478508105004bebd9d4c43ba09d2c9d:research/protocols/W2-LU1-R1-gate.json"
CUSTODY = "39da025c643a7951e286de42214c031dc3181b94:workstreams/tensor_networks/language_dev_custody/sealed.json"
SENSITIVITY = "ea1d977da8b1f103b8fa086c99d8fa8d480fc734:workstreams/reviewer/language_efficiency/W2_LU1_SPAN_SENSITIVITY.json"
ARMS = ("ordinary_kd", "registered_trig_r1", "candidate_trig_r1")
CONTRASTS = ((2, 0), (1, 0), (2, 1))


def blob(name):
    return subprocess.check_output(["git", "show", name])


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def practical(delta, means):
    margin = .02
    tol = 16 * math.ulp(max(1., *map(abs, means)))
    if abs(abs(delta)-margin) <= tol or abs(delta) < margin:
        return "inside practical band"
    return "observed material benefit" if delta < 0 else "observed material harm"


def approx(a, b):
    assert math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)


def contrast(names, count, a, b, bootstrap=True):
    n = sum(count[k] for k in names)
    sums = [math.fsum(v[k] for k in names) for v in (a, b)]
    means = [v/n for v in sums]
    diffs = [a[k]-b[k] for k in names]
    dsum = math.fsum(diffs)
    effect = dsum/n
    per_article = [diff/count[k] for k, diff in zip(names, diffs)]
    countvec = [count[k] for k in names]
    loo = [(dsum-d)/(n-c) for d,c in zip(diffs,countvec)]
    result = {"articles": len(names), "owned": n, "arm_mean_nll": means,
              "arm_ppl": [math.exp(v) for v in means], "delta_nats_per_target": effect,
              "ppl_ratio": math.exp(effect), "practical_band": practical(effect, means),
              "median_article_delta": median(per_article), "improved": sum(v<0 for v in per_article),
              "worsened": sum(v>0 for v in per_article), "tied": sum(v==0 for v in per_article),
              "leave_one_article_out_range": [min(loo), max(loo)],
              "per_article": [{"id":k, "n":c, "delta_nll_per_target":diff/c,
                               "weighted_contribution":diff/n} for k,c,diff in zip(names,countvec,diffs)]}
    if bootstrap:
        gen = np.random.Generator(np.random.PCG64(219837))
        draws = gen.integers(0,len(names),size=(10000,len(names)))
        boots = np.asarray(diffs)[draws].sum(axis=1)/np.asarray(countvec)[draws].sum(axis=1)
        result["descriptive_article_bootstrap_95"] = np.quantile(boots,[.025,.975]).tolist()
    return result


def check_receipt(raw):
    plan = json.loads(blob(PLAN))
    gate_bytes = blob(GATE)
    gate = json.loads(gate_bytes)
    cust = json.loads(blob(CUSTODY))
    sens = json.loads(blob(SENSITIVITY))
    assert digest(plan) == gate["compiled_plan_sha256"]
    assert raw["status"] == "complete" and raw["seed"] == 209837
    assert raw["gate_sha256"] == sha256(gate_bytes).hexdigest()
    assert 0 < raw["invocation_wall_s"] <= gate["limits"]["max_utility_wall_s"]
    docs = {a["document_id"]:a for a in cust["cases"]}
    names = list(docs)
    assert names == sorted(names) and len(names) == 28
    counts = {k:docs[k]["owned_targets"] for k in names}
    assert sum(counts.values()) == 118080
    owner_keys = {k:[[k,i] for i in range(1,counts[k]+1)] for k in names}
    owner_sha = digest([v for group in owner_keys.values() for v in group])
    assert owner_sha == cust["ordered_owner_keys_sha256"] == plan["development"]["ownership_sha256"]
    assert [(r["document_id"],r["source_group"],r["token_ids_sha256"],r["owned_targets"]) for r in plan["development"]["articles"]] == [
        (k, docs[k]["source_group"],docs[k]["token_ids_sha256"],counts[k]) for k in names]
    assert plan["workload"]["paired_endpoints"]["127"] == {"update_count":127,"owned_train_targets":32976,
        "window_tape_sha256":"c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"}
    assert [r["arm"] for r in raw["arms"]] == plan["arm_order"] and set(plan["arm_order"]) == set(ARMS)
    losses, marks = {}, {}
    for arm in raw["arms"]:
        name = arm["arm"]
        assert arm["applied_updates"] == 127 and arm["owned_training_targets"] == 32976
        assert arm["initialization_sha256"] == gate["expected_student_initialization_sha256"]
        assert len(arm["endpoints"]) == 1
        end = arm["endpoints"][0]
        assert end["arm"] == name and end["step"] == 127 and end["owned_targets"] == 118080
        assert [r["article_id"] for r in end["articles"]] == names
        losses[name] = {}
        for k, entry in zip(names, end["articles"], strict=True):
            article = entry["per_article"]
            denom = counts[k]
            assert entry["dev_ids_sha256"] == owner_sha and article["valid_tokens"] == denom
            assert article["owned_key_sha256"] == digest(owner_keys[k])
            assert article["attention_execution"] == "independent right-padded public causal rows"
            assert article["nll_precision"] == "float64" and len(article["documents"]) == 1
            doc = article["documents"][0]
            assert doc["id"] == k and doc["owned_targets"] == denom
            loss = doc["nll_sum"]
            approx(loss,article["total_nll"])
            assert loss >= 0
            approx(loss/denom,article["mean_nll"])
            approx(math.exp(loss/denom),article["perplexity"])
            losses[name][k] = loss
        total = math.fsum(losses[name].values())
        approx(total,end["nll_sum"])
        approx(total/118080,end["mean_nll"])
        approx(math.exp(total/118080),end["perplexity"])
        marks[name] = {key:arm[key] for key in ("checkpoint_sha256","student_tensor_sha256","initialization_sha256")}
    subset = sens["ordered_sensitivity_ids"]
    assert len(subset) == 26 and set(names)-set(subset) == {"wikitext2:dev:row3141","wikitext2:dev:row3266"}
    assert sum(counts[k] for k in subset) == 115741
    scores = {}
    for cand, base in CONTRASTS:
        label = f"{ARMS[cand]} minus {ARMS[base]}"
        scores[label] = {"primary_population":contrast(names,counts,losses[ARMS[cand]],losses[ARMS[base]]),
                         "span_sensitivity":contrast(subset,counts,losses[ARMS[cand]],losses[ARMS[base]],False)}
    return {"status":"complete","marks":marks,"development_owners_sha256":owner_sha,"contrasts":scores,
            "invocation_wall_s":raw["invocation_wall_s"],"seed":raw["seed"]}


def self_check():
    assert practical(.51-.49,[.51,.49]) == "inside practical band"
    assert practical(.49-.51,[.49,.51]) == "inside practical band"
    assert practical(-.020001,[8.,8.]) == "observed material benefit"
    x = contrast(["s","l"],{"s":1,"l":100},{"s":10.,"l":95.},{"s":1.,"l":100.})
    assert x["improved"] == x["worsened"] == 1 and x["delta_nats_per_target"] == 4/101
    assert x["leave_one_article_out_range"] == [-.05,9.]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("native_latest_status", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    self_check()
    if args.native_latest_status:
        assert args.output
        payload = args.native_latest_status.read_bytes()
        result = check_receipt(json.loads(payload))
        result["native_latest_status_sha256"] = sha256(payload).hexdigest()
        args.output.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
