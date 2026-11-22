"""Recompute the preregistered post-return comparisons from sealed endpoint receipts."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from run_gmatch import ARM, OWNERS, PLAN, need

CONTROLS = ("covered_trig_r1", "ordinary_kd", "registered_trig_r1", "candidate_trig_r1", "causal_minilm")
EXCLUSIONS = {"wikitext2:dev:row3141", "wikitext2:dev:row3266"}


def digest(value, *, ensure_ascii=False):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=ensure_ascii,
                             allow_nan=False).encode()).hexdigest()


def load_sealed(path, expected):
    binary=Path(path).read_bytes()
    need(sha256(binary).hexdigest()==expected, "Endpoint or input plan bytes differ from the signed receipt.")
    return json.loads(binary)


def endpoint_stats(endpoint, arm, documents):
    rows=endpoint["articles"]
    need(endpoint["arm"]==arm and endpoint["step"]==127 and endpoint["owned_targets"]==118080
         and len(rows)==len(documents)==28, "Unexpected arm, dose or number of scored articles.")
    stats={}
    for row, doc in zip(rows,documents,strict=True):
        doc_id,n=doc["document_id"],doc["owned_targets"]
        val=row["per_article"]
        need(row["article_id"]==doc_id and row["dev_ids_sha256"]==OWNERS and val["valid_tokens"]==n
             and val["owned_key_sha256"]==digest([(doc_id,t) for t in range(1,n+1)])
             and type(val["total_nll"]) in (int,float) and math.isfinite(val["total_nll"]) and val["total_nll"]>=0,
             "Invalid per-article target ownership, order or NLL.")
        stats[doc_id]=(n,val["total_nll"])
    total=math.fsum(y for _,y in stats.values())
    need(math.isclose(total,endpoint["nll_sum"],rel_tol=1e-12) and
         math.isclose(total/118080,endpoint["mean_nll"],rel_tol=1e-12) and
         math.isclose(math.exp(total/118080),endpoint["perplexity"],rel_tol=1e-12),
         "Stored endpoint summary disagrees with the article sufficient statistics.")
    return stats


def pruned_stats(candidate, comparison, ids):
    targets=sum(candidate[d][0] for d in ids)
    left=math.fsum(candidate[d][1] for d in ids)/targets
    right=math.fsum(comparison[d][1] for d in ids)/targets
    diff=math.fsum(candidate[d][1]-comparison[d][1] for d in ids)/targets
    loo={d:math.fsum(candidate[k][1]-comparison[k][1] for k in ids if k!=d)/(targets-candidate[d][0])
         for d in ids}
    return {"articles":len(ids),"owned_targets":targets,"perplexity_candidate":math.exp(left),
            "perplexity_control":math.exp(right),"mean_nll_candidate":left,"mean_nll_control":right,
            "candidate_minus_control_nats":diff,"leave_one_out_nats_by_article":loo,
            "leave_one_out_min":min(loo.values()),"leave_one_out_max":max(loo.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",nargs=2,required=True,metavar=("FILE","SHA256"))
    p.add_argument("--candidate",nargs=2,required=True,metavar=("FILE","SHA256"))
    p.add_argument("--control",action="append",nargs=3,required=True,metavar=("ARM","FILE","SHA256"))
    args=p.parse_args()
    plan=load_sealed(*args.plan)
    need(digest(plan,ensure_ascii=True)==PLAN and plan["development"]["ownership_sha256"]==OWNERS,"Wrong frozen utility plan.")
    docs=plan["development"]["articles"]
    roster=[d["document_id"] for d in docs]
    need(len(set(roster))==28 and EXCLUSIONS<=set(roster) and len(args.control)==len(CONTROLS)
         and {r[0] for r in args.control}==set(CONTROLS), "Wrong preregistered articles/controls.")
    candidate=endpoint_stats(load_sealed(*args.candidate),ARM,docs)
    out={}
    for arm,path,blob_hash in args.control:
        ref=endpoint_stats(load_sealed(path,blob_hash),arm,docs)
        full=pruned_stats(candidate,ref,roster)
        span=pruned_stats(candidate,ref,[d for d in roster if d not in EXCLUSIONS])
        need(full["owned_targets"]==118080 and span["owned_targets"]==115741,"Wrong exact primary or sensitivity owners.")
        out[arm]={"full_development":full,"span_sensitivity":span}
    primary=out["covered_trig_r1"]["full_development"]
    delta=primary["candidate_minus_control_nats"]
    decision=("favors_coverage_at_practical_threshold_on_this_seed" if delta>=.02 and primary["leave_one_out_min"]>0
              else "favors_sparse_at_practical_threshold_on_this_seed" if delta<=-.02 and primary["leave_one_out_max"]<0
              else "no_practically_resolved_primary_effect_on_this_seed")
    print(json.dumps({"candidate":ARM,"primary_control":"covered_trig_r1","primary_decision":decision,
                      "comparisons":out,"scope":"one reused development seed and cohort"},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
