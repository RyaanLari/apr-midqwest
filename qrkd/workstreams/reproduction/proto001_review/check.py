"""Independent checks of P1/A1; synthetic scores and official-training-only raw groups."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from scipy.stats import t
import torch

from workstreams.reproduction.rep001.queue import CONFIG
from workstreams.reproduction.rep001.train_groups import rows
from workstreams.reviewer.proto001 import rules


def require_rejection(action):
    try:
        action()
    except (KeyError, ValueError):
        return
    raise AssertionError("Expected rejection")


def hash_group(content):
    return hashlib.sha256(content).hexdigest()


def real_training(directory):
    conf = json.loads(CONFIG.read_bytes())
    output = {}
    for ds, params in conf["datasets"].items():
        items = [{"id":i,"content":hash_group(buf.tobytes(order="C")),"split":"train"}
                 for i,(buf, _) in enumerate(rows(ds,directory))]
        n = len(items)
        ids = torch.randperm(n, generator=torch.Generator().manual_seed(conf["split_seed"])).tolist()
        cut = params["dev_count"]
        rep_fit = set(ids[cut:])
        actual = rules.allocation(ds,items)
        overlap = Counter()
        dev_examples = []
        for item in items:
            record = json.dumps(["qrkd-PROTO001-v1-dev-groups",ds,item["content"]],
                                separators=(",",":"),ensure_ascii=False).encode("utf-8")
            raw = int(hashlib.sha256(record).hexdigest()[:8],16)
            lane = "dev" if Fraction(raw,2**32) >= Fraction(9,10) else "train"
            assert actual[item["id"]] == {"component":item["content"],"lane":lane}
            rep_side = "fit" if item["id"] in rep_fit else "development"
            overlap[(rep_side,lane)] += 1
            if rep_side == "fit" and lane == "dev" and len(dev_examples) < 3:
                dev_examples.append(item["id"])
        assert sum(overlap.values()) == n and overlap["fit","dev"] > 0
        capped = rules.select_ids(actual,ds,"dev",2048)
        assert len(capped) == 2048
        output[ds] = {"raw_train_rows":n, "rep_fit_on_capped_comparative_dev":len(set(capped)&rep_fit),
                      "rep_fit_examples_in_comparative_dev":dev_examples,
                      "split_by_original_rep_then_comparative":{" / ".join(k):v for k,v in sorted(overlap.items())}}
    return output


def synthetic_groups():
    def row(i,key,split,*tags):
        return {"id":i,"content":hash_group(key.encode()),"split":split,"provenance":list(tags)}
    series = [row("a","a","train","A:u"),row("b","b","dev","A:u","B:v"),
              row("c","c","test","B:v","D:q"),row("d","d","test","D:q"),
              row("ind","e","test","B:u")]
    for i in range(180):
        for version in ("alias0","alias1"):
            series.append(row(f"{i}-{version}",f"source-{i}","test"))
    result = rules.allocation("ptb",series)
    assert result == rules.allocation("ptb",series[::-1])
    assert result["b"]["lane"] == result["c"]["lane"] == result["d"]["lane"] == "excluded_known_overlap"
    assert result["a"]["lane"] == "train" and result["ind"]["lane"] != "excluded_known_overlap"
    memberships = {}
    for lane in ("rep","core","extension","transfer"):
        ids = rules.select_ids(result,"ptb",lane,3)
        groups = {result[i]["component"] for i in ids}
        assert len(groups) == 3 and set(ids) == {i for i,v in result.items() if v["component"] in groups}
        memberships[lane] = set(ids)
        rules.verify_evaluated_ids(ids,ids[::-1])
        require_rejection(lambda:rules.verify_evaluated_ids(ids,ids + [ids[0]]))
        require_rejection(lambda:rules.verify_evaluated_ids(ids,ids[:-1]))
    assert len(set.union(*memberships.values())) == sum(map(len,memberships.values()))
    return {"component_bridge":sorted(k for k in ("a","b","c","d") if result[k]["lane"] == "excluded_known_overlap"),
            "three_group_cap_counts":{k:len(v) for k,v in memberships.items()}}


def stats_checks():
    domains = ("mnist","wikitext2")
    def prefixed(terms): return {f"{domain}_{term}" for domain in domains for term in terms}
    ids = {"C01":prefixed(("kd_trial","kd_compute")), "C02":prefixed(("portfolio_trial","portfolio_compute")),
           "C03":prefixed(("permute","collapse","random_teacher","matched_noise")),
           "C04":prefixed(("layer","pool","normalize","pairs","scale")),
           "C05":{"cifar10_compact","ptb_gpt2_384","imdb_gpt2_384","wikitext2_gpt2_256"}}
    seeds = rules.DESIGN["confirmation_seeds"]
    assert len(seeds) == len(set(seeds)) == 8
    assert set(seeds).isdisjoint(rules.DESIGN["development_seeds"]+rules.DESIGN["bank_seeds"]+
                                 json.loads(CONFIG.read_bytes())["student_seeds"])
    assert rules.score("language",[(22.,2),(9.,18)])==31/20
    require_rejection(lambda:rules.score("vision",[(.4,10)]))
    require_rejection(lambda:rules.score("language",[(float("nan"),1)]))
    errors = []
    effects = [Fraction(x,1000) for x in (-5,7,3,-1,16,1,8,19)]
    avg = sum(effects)/8
    var = sum((x-avg)**2 for x in effects)/7
    for question,registered in ids.items():
        assert registered == set(rules.DESIGN["confirmation"]["comparison_ids"][question])
        radius = float(t.ppf(1-.05/(2*len(registered)),7))*math.sqrt(var/8)
        for comparison in sorted(registered):
            vision = comparison.startswith(("mnist","cifar10"))
            metric = "vision" if vision else "language"
            base = Fraction(73,100) if vision else Fraction(13,4)
            ref = dict.fromkeys(seeds,float(base))
            cand = {s:float(base+(1 if vision else -1)*d) for s,d in zip(seeds,effects)}
            r = rules.compare(question,comparison,metric,cand,ref)
            errors += [abs(a-b) for a,b in zip(r["bounds"],[float(avg)-radius,float(avg)+radius])]
            assert abs(r["mean"]-float(avg))<1e-12
            require_rejection(lambda:rules.compare(question,comparison,metric,dict(list(cand.items())[:-1]),ref))
            require_rejection(lambda:rules.compare(question,comparison,"language" if vision else "vision",cand,ref))
    assert max(errors)<1e-10
    lo, hi = dict.fromkeys(seeds,.5),dict.fromkeys(seeds,.51)
    for a,b in ((lo,hi),(hi,lo)):
        assert rules.compare("C01","mnist_kd_trial","vision",a,b)["decision"] == "practical_equivalence"
    a,b = dict.fromkeys(seeds,4.),dict.fromkeys(seeds,4.02)
    for cand,ref in ((a,b),(b,a)):
        assert rules.compare("C01","wikitext2_kd_trial","language",cand,ref)["decision"] == "practical_equivalence"
    dseeds = rules.DESIGN["development_seeds"]
    incomplete = {dseeds[0]: 1.}
    equal = dict.fromkeys(dseeds,.73)
    valid = [("z",0,equal),("a",1,equal),("b",0,equal),("strong_but_failed",0,incomplete)]
    assert rules.choose(valid,"vision") == ("b",0)
    return {"family_sizes":{k:len(v) for k,v in ids.items()}, "interval_endpoint_max_error":max(errors),
            "two_sided_exact_margin_cases":4, "unequal_count_token_nll":31/20,
            "missing_pair_rejections":sum(map(len,ids.values())), "wrong_metric_rejections":sum(map(len,ids.values()))}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("training",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    result={"real_train":real_training(args.training),"synthetic_group_check":synthetic_groups(),"stats":stats_checks()}
    with args.output.open("x",encoding="utf8",newline="\n") as handle:
        json.dump(result,handle,indent=2,sort_keys=True)
        handle.write("\n")
