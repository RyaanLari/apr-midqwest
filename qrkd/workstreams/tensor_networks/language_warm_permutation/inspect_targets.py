"""Reconcile a native fitting bank and contract the four original frozen-CPU student Grams."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path

from target_bank import make_plan, pack, require


HERE=Path(__file__).resolve().parent
WITNESS=HERE.parent/"language_warm_suffix"/"full-suffix.json"
GRAM_SHA="d02f2621dedf55678b62a82477bcbf079a9e1b19d108597d12f01326de2f72f4"


def checked_field(plan, receipt):
    require(receipt["plan_sha256"]==plan["plan_sha256"], "Wrong field roster")
    records=receipt["rows"]
    require(len(records)==len(plan["rows"]), "Wrong field size")
    by={r["step"]:r for r in records}
    source, displaced = Counter(), Counter()
    source_slots, displaced_slots = Counter(), Counter()
    streams=[sha256(),sha256()]
    changed=cross=0
    for p,r in zip(plan["rows"],records,strict=True):
        require(all(r[k]==v for k,v in p.items()),"Wrong fitting or donor identity")
        a,b=r["aligned_values"],r["displaced_values"]
        require(len(a)==len(b)==p["pair_occurrences"] and all(isfinite(x) and 0<=x<=1 for x in a+b),"Bad target field")
        expected=by[p["donor_step"]]["aligned_values"] if p["donor_step"] is not None else []
        require(pack(expected)==pack(b),"Wrong donor values")
        for axis,(v,coll,slots) in enumerate(((a,source,source_slots),(b,displaced,displaced_slots))):
            bits=pack(v)
            require(sha256(bits).hexdigest()==r[("aligned_sha256","displaced_sha256")[axis]],"Bad native vector digest")
            streams[axis].update(bits); coll[bits]+=1
            seen={}
            for j,(edge,cell) in enumerate(zip(p["pair_indices"],v,strict=True)):
                value=pack([cell]); slots[j,value]+=1
                require(seen.setdefault(tuple(edge),value)==value,"Changed duplicate occurrence")
        if p["pair_occurrences"]:
            changed+=int(pack(a)!=pack(b));cross+=int(p["article_id"]!=p["donor_article_id"])
    require(receipt["vector_marginals_equal"] and receipt["edge_role_marginals_equal"],"Native marginal checks failed")
    require(source==displaced and source_slots==displaced_slots,"Vector or positional marginal drift")
    require(changed==receipt["changed_vectors"] and cross==receipt["cross_article"] and receipt["active"]==126 and changed>0,"Wrong active intervention counts")
    require([s.hexdigest() for s in streams]==[receipt["aligned_stream_sha256"],receipt["displaced_stream_sha256"]],"Stream mismatch")
    return by


def coefficients(student, target):
    return [n*(x-y) for n,x,y in zip((2,1,1),student,target,strict=True)]


def bilinear(h, a, b):
    return fsum(a[i]*h[i+1][j+1]*b[j] for i in range(3) for j in range(3))


def metrics(h,a):
    norm=sqrt(bilinear(h,a,a))
    base=sqrt(h[0][0])
    dot=fsum(x*y for x,y in zip(h[0][1:],a,strict=True))
    return {"weighted_relation_l2":norm,"ratio_to_ordinary":norm/base,
            "signed_cosine_to_ordinary":dot/(base*norm) if norm else None}


def observe(bank_bytes, gram_bytes, plan):
    require(sha256(gram_bytes).hexdigest()==GRAM_SHA, "Wrong prior four fitting Grams")
    receipt=json.loads(bank_bytes)
    rows=checked_field(plan,receipt)
    original=json.loads(gram_bytes)["anchors"]
    probes=[]
    for row in original:
        step=row["anchor_step"]; source=rows[step]
        require(source["batch_sha256"]==row["batch_sha256"] and source["article_id"]==row["first_B1"] and
                source["first_B1_start"]==row["start"] and source["first_B1_end"]==row["end"],"Historical anchor mismatch")
        old=row["teacher"]
        a=[source["aligned_values"][i] for i in (0,1,3)]
        b=[source["displaced_values"][i] for i in (0,1,3)]
        h=row["gram"]
        c,x,y=[coefficients(row["student"],t) for t in (old,a,b)]
        m0,ma,mb=[metrics(h,k) for k in (c,x,y)]
        na,nb=ma["weighted_relation_l2"],mb["weighted_relation_l2"]
        probes.append({"step":step,"donor":source["donor_step"],"batch_sha256":row["batch_sha256"],
                       "source_article":source["article_id"],"donor_article":source["donor_article_id"],
                       "cpu_historical_native":m0,"native_aligned_teacher_with_CPU_jacobians":ma,
                       "displaced_with_CPU_jacobians":mb,"native_aligned_vs_historical_max_value_abs":max(abs(q-r) for q,r in zip(a,old)),
                       "native_displaced_vs_aligned_max_value_abs":max(abs(q-r) for q,r in zip(a,b)),
                       "displaced_to_aligned_norm_ratio":nb/na if na else None,
                       "aligned_displaced_relation_cosine":bilinear(h,x,y)/(na*nb) if na and nb else None})
    return {"evidence":"native frozen teacher target bank, prior CPU frozen student kernel/Jacobians and ordinary KD gradient",
            "scope":"four historical fitting anchors at exactly step127; reconciliation uses CPU student linearization, not actual GPU trajectory gradients",
            "bank_file_sha256":sha256(bank_bytes).hexdigest(),"gram_sha256":GRAM_SHA,"plan_sha256":plan["plan_sha256"],
            "nonempty":receipt["active"],"changed_vector_hashes":receipt["changed_vectors"],
            "cross_article":receipt["cross_article"],"source_and_slot_histograms_verified":True,"rows":probes}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",required=True,type=Path)
    p.add_argument("--witness",type=Path,default=WITNESS)
    p.add_argument("--grams",type=Path,default=HERE.parent/"language_warm_teacher_identity"/"gram.json")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=observe(a.bank.read_bytes(),a.grams.read_bytes(),make_plan(a.witness))
    data=json.dumps(result,allow_nan=False,indent=2)+"\n"
    if a.output:
        with a.output.open("xb") as f:
            f.write(data.encode())
    print(data)
