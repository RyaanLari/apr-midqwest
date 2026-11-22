"""Identify legacy feature-model exposure without labels, then check the predetermined subset."""
import argparse
import gzip
from pathlib import Path
import json

from cohorts import CFG,save,sha

HERE=Path(__file__).resolve().parent


def lock(canonical):
    a=canonical/"artifacts"
    p=a/"train-001-t1-mnist-fixed/dataset.json"
    old=json.loads(p.read_bytes())
    c=json.loads((HERE/"cohorts.json").read_bytes())
    ledger=a/"proto001-group-ledger-v1/vision/mnist.rows.jsonl.gz"
    assert sha(ledger)==c["component_ledger_sha256"]
    with gzip.open(ledger,"rt",encoding="utf8") as f:
        groups={int(r["id"][6:]):r["component"] for line in f if '"id":"train:' in line for r in [json.loads(line)]}
    train={groups[i] for i in old["train"]}
    dev={groups[i] for i in old["dev"]}
    seen=train|dev
    return {"original_source_run":"train-001-t1-mnist-fixed","source_manifest_sha256":sha(p),
            "old_fit_rows":len(old["train"]),"old_dev_rows":len(old["dev"]),"old_fit_components":len(train),
            "old_dev_components":len(dev),"overlap_counts":{k:{"fit":sum(groups[i] in train for i in c[k]),
                "dev":sum(groups[i] in dev for i in c[k])} for k in ["train","probes","quality"]},
            "primary_count":len(c["quality"]),"excluded_quality":[{"slot":j,"physical_id":i,"source_lane":"fit" if groups[i] in train else "dev"}
                for j,i in enumerate(c["quality"]) if groups[i] in seen],"sensitivity_count":sum(groups[i] not in seen for i in c["quality"]),
            "scope":"Predetermined subset excluding every source-run group for the surrogate's supplied feature models. Earlier campaign-wide REP published-training exposure persists."}


def reduce(raw,canonical):
    from analyze import outcome,stats
    q=json.loads((raw/"quality.json").read_bytes())
    policy=json.loads((HERE/"quality_sensitivity.json").read_bytes())
    assert policy==lock(canonical)
    omit={v["slot"] for v in policy["excluded_quality"]}
    rows={}
    for r in q["rows"]:
        keys=r["condition"],r["seed"],r["arm"],r["view"]
        assert sum(r["correct_by_image"])==r["correct"]
        kept=[i for i in range(r["count"]) if i not in omit]
        assert len(kept)==policy["sensitivity_count"]
        rows[keys]={"accuracy":sum(r["correct_by_image"][i] for i in kept)/len(kept),
                    "ce":sum(r["ce_by_image"][i] for i in kept)/len(kept)}
    summary={}
    for cond,arms in CFG["arms"].items():
        for arm in arms:
            for view in ("clean","shifted"):
                a=[rows[cond,s,arm,view] for s in CFG["seeds"]]
                b=[rows[cond,s,"STRUCT",view] for s in CFG["seeds"]]
                summary[f"{cond}/{arm}/{view}"]={key:{"absolute":stats([v[key] for v in a]),
                        "versus_struct":outcome([x[key]-y[key] for x,y in zip(a,b)],margin)}
                            for key,margin in (("accuracy",.01),("ce",.03))}
    return {"policy_sha256":sha(HERE/"quality_sensitivity.json"),"count":policy["sensitivity_count"],"cells":summary}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["lock","reduce"])
    p.add_argument("canonical",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--raw",type=Path)
    args=p.parse_args()
    result=lock(args.canonical) if args.stage=="lock" else reduce(args.raw,args.canonical)
    save(args.output,result)
