"""Independent post-lock confirmation arithmetic on the custodian's compact original-article sums."""
import argparse
import hashlib
import json
import math
import subprocess
from fractions import Fraction

import numpy as np
from scipy.stats import t
from inference import summarize

KD, R1 = "ordinary_kd","row_l2_sparse_r1"
ROSTER = "139f918c2803b6510c646f822b76e91fe64e1165:workstreams/tensor_networks/language_small_effect_roster/roster.json"
REFERENCE = "9703dbfe1cd110441d2585f0d41e611c2a641da6:workstreams/quantum_extensions/language_small_effect_blinding/reference.json"
EXCLUDED = {"wikitext2:dev:row3141","wikitext2:dev:row3266"}
TEACHER = "50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"


def git_json(obj, sha):
    raw=subprocess.check_output(["git","show",obj])
    if hashlib.sha256(raw).hexdigest()!=sha: raise ValueError("Immutable Git digest differs")
    return json.loads(raw)


def reduce(pack, decision, roster, articles):
    n=decision["confirmation_n"]
    if decision.get("execution_id")!="W2-SMALL-R1-P8" or decision.get("status")!="variance_and_wall_eligible_pending_signed_confirmation_release":
        raise ValueError("Confirmed authorization and independent positive size decision required")
    if pack["stage"]!="confirmation" or not 8<=n<=72 or len(pack["pairs"])!=n:
        raise ValueError("The received complete cohort must be the disjoint registered confirmation")
    expected=roster["confirmation"][:n]
    ids=[r["id"] for r in articles]
    owners=np.array([r["owned"] for r in articles],dtype=np.int64)
    assert len(set(ids))==28 and sum(owners)==118080
    pair_sums=[]; arm_sums={KD:[],R1:[]}
    initials=set()
    for row, spec in zip(pack["pairs"],expected,strict=True):
        if (row["index"],row["master_seed"],row["arm_order"])!=(spec["index"],spec["master_seed"],spec["arm_order"]):
            raise ValueError("Roster prefix or order differs")
        if row["teacher_sha256"]!=TEACHER or row["initialization_sha256"] in initials or set(row["arms"])!={KD,R1}:
            raise ValueError("Teacher, arms or starting-state diversity differs")
        initials.add(row["initialization_sha256"])
        for arm in (KD,R1):
            vals=row["arms"][arm]["article_nll_sums"]
            if len(vals)!=28 or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in vals):
                raise ValueError("Invalid article totals")
            arm_sums[arm].append(list(map(lambda x:Fraction.from_float(float(x)),vals)))
        pair_sums.append([b-a for a,b in zip(arm_sums[KD][-1],arm_sums[R1][-1],strict=True)])

    def panel(columns,bootstrap_seed):
        totals=int(sum(owners[columns]))
        ds=[sum(row[c] for c in columns)/totals for row in pair_sums]
        full=summarize(ds,n)
        # Second support check using centered paired covariance and a SciPy lower-tail quantile.
        f=np.asarray([float(x) for x in ds])
        ci=np.mean(f)+np.array([-1,1])*t.ppf(.975,len(f)-1)*np.std(f,ddof=1)/math.sqrt(n)
        assert np.allclose(full["ci95"],ci,rtol=0,atol=2e-15)
        article=[float(sum(row[c] for row in pair_sums)/n) for c in columns]
        normalized=[d/int(owners[c]) for c,d in zip(columns,article,strict=True)]
        loo={ids[c]:float(sum(sum(row[j] for j in columns if j!=c) for row in pair_sums)
                          / (n*(totals-int(owners[c])))) for c in columns}
        # Fixed paired article resampling conditions on the observed students. Each draw
        # preserves both arms and all seeds for the same complete article, with its owners.
        draws=np.random.Generator(np.random.PCG64(bootstrap_seed)).integers(0,len(columns),(10000,len(columns)))
        sampled=np.asarray(article)[draws].sum(axis=1)/owners[columns][draws].sum(axis=1)
        return {"owners_per_arm":totals,"article_count":len(columns),"seed_inference":full,
                "per_seed_delta":{str(r["master_seed"]):float(d) for r,d in zip(expected,ds,strict=True)},
                "article_mean_delta_per_owner":dict(zip((ids[c] for c in columns),normalized,strict=True)),
                "leave_one_article_out_paired_mean":loo,
                "article_bootstrap_conditional_on_observed_seeds":{"rng":"PCG64","seed":bootstrap_seed,
                     "replicates":len(sampled),"interval":np.quantile(sampled,[.025,.975]).tolist()},
                "mean_arm_nll_over_seeds":{arm:float(sum(sum(row[c] for c in columns) for row in rows)/(n*totals))
                                           for arm,rows in arm_sums.items()}}
    all28=list(range(len(ids)))
    keep26=[c for c in all28 if ids[c] not in EXCLUDED]
    assert len(keep26)==26 and sum(owners[keep26])==115741
    return {"primary28":panel(all28,219837),"sensitivity26":panel(keep26,219837),
            "uncertainty_unit":"fresh training seed pair, conditional on the exact article panel and fixed tape",
            "article_resampling_interpretation":"conditional diagnostic on these observed paired students"}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("decision-ref","decision-sha","compact-ref","compact-sha"):p.add_argument("--"+k,required=True)
    a=p.parse_args()
    decision=git_json(a.decision_ref,a.decision_sha)
    if decision.get("status")!="variance_and_wall_eligible_pending_signed_confirmation_release" or not 8<=decision.get("confirmation_n",0)<=72:
        p.error("Refusing to open a scientific file before an eligible signed lock")
    roster=git_json(ROSTER,"a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0")
    reference=git_json(REFERENCE,"0572461a498bf63319b73dbccc7898cf98ad1c932f5e92c85a4fc8c7bb0efdcf")
    pack=git_json(a.compact_ref,a.compact_sha)
    print(json.dumps(reduce(pack,decision,roster,reference["articles"]),allow_nan=False,indent=2))
