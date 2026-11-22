"""Independent fixed-N arithmetic for W2-EARLY32. No training, model or corpus access."""
from fractions import Fraction
from hashlib import sha256
import json
import math
from statistics import mean
import subprocess

M=0.0013292435495019404
DROP={"wikitext2:dev:row3141","wikitext2:dev:row3266"}
WITNESS="31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734:handoff/language-pair-coverage-v1/gmatch/runner/training-witness.json"
ARTICLE_REF="b296757a0c005ee5dadd80043adcf9e84b2ba8c4:workstreams/quantum_extensions/language_small_effect_blinding/reference.json"

def canonical(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def checked(ref, expected):
    raw=subprocess.check_output(["git","show",ref])
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Pinned fitting witness or public article metadata changed")
    return json.loads(raw)

def reference():
    old=checked(WITNESS,"837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791")
    articles=checked(ARTICLE_REF,"0572461a498bf63319b73dbccc7898cf98ad1c932f5e92c85a4fc8c7bb0efdcf")["articles"]
    rows=old["steps"][:32]
    assert [r["step"] for r in rows]==list(range(1,33))
    assert sum(r["owned_targets"] for r in rows)==8365 and [r["pair_occurrences"] for r in rows]==[4]*32
    assert canonical(rows)=="f969ef22ef43726a54beb9f1ca30d6109f2a08bd16866c53e49bd63039e7fe7c"
    assert len(articles)==len({r["id"] for r in articles})==28 and sum(r["owned"] for r in articles)==118080
    assert {r["id"] for r in articles}>=DROP and sum(r["owned"] for r in articles if r["id"] not in DROP)==115741
    return rows,articles

def critical():
    # t_5 with t = sqrt(5)*tan(theta) has density proportional to cos(theta)^4.
    def cdf(t):
        theta=math.atan(t/math.sqrt(5))
        piece=(3*theta/8+math.sin(2*theta)/4+math.sin(4*theta)/32)
        return .5 + piece/(3*math.pi/8)
    lo,hi=2.,3.
    for _ in range(60):
        mid=(lo+hi)/2
        if cdf(mid)<.975:lo=mid
        else:hi=mid
    return (lo+hi)/2

def decide(lower, upper, center):
    if not (math.isfinite(lower) and math.isfinite(upper) and lower<=upper):
        raise ValueError("Invalid interval")
    if upper<0 and center<=-Fraction.from_float(M):
        return "eligible_for_separate_matched_classical_followup"
    if lower > -M:
        return "excludes_gain_of_M_at_this_dose"
    return "uncertain_at_M"

def paired_summary(differences):
    if len(differences)!=6:
        raise ValueError("Exactly six independently registered pairs are required")
    x=[Fraction(v) for v in differences]
    center=sum(x)/6
    sd=math.sqrt(float(sum((v-center)**2 for v in x)/5))
    half=critical()*sd/math.sqrt(6)
    lo,hi=float(center)-half,float(center)+half
    return dict(differences_nats=list(map(float,x)),mean=float(center),sd=sd,se=sd/math.sqrt(6),df=5,
                t_975=critical(),ci95=[lo,hi],half_width=half,decision=decide(lo,hi,center),
                leave_one_seed_out_means=[float((6*center-v)/5) for v in x],zero_empirical_sd=sd==0)

def evaluate(seed_order, paired_articles, articles):
    if len(seed_order)!=len(set(seed_order)) or len(seed_order)!=6 or set(paired_articles)!=set(seed_order):
        raise ValueError("Six different enrolled pairs are required")
    ids=[a["id"] for a in articles]
    owned={a["id"]:a["owned"] for a in articles}
    raw={}
    for seed in seed_order:
        arms=paired_articles[seed]
        if set(arms)!={"ordinary_kd","row_l2_sparse_r1"} or any(set(v)!=set(ids) for v in arms.values()):
            raise ValueError("Wrong articles/arms")
        if any(not math.isfinite(v) or v<0 for values in arms.values() for v in values.values()):
            raise ValueError("Invalid article numerator")
        raw[seed]={aid:Fraction(arms["row_l2_sparse_r1"][aid])-Fraction(arms["ordinary_kd"][aid]) for aid in ids}
    def differences(panel):
        count=sum(owned[a] for a in panel)
        return [sum(raw[s][a] for a in panel)/count for s in seed_order]
    fixed=[a for a in ids if a not in DROP]
    if len(fixed)!=26 or sum(owned[a] for a in fixed)!=115741 or len(ids)!=28 or sum(owned.values())!=118080:
        raise ValueError("Wrong owner panel")
    primary=paired_summary(differences(ids))
    arm_metrics={}
    for seed in seed_order:
        arm_metrics[seed]={}
        for arm,values in paired_articles[seed].items():
            nll=float(sum(Fraction(v) for v in values.values())/118080)
            arm_metrics[seed][arm]={"nll":nll,"ppl":math.exp(nll)}
    primary["context_only_nats"]={"revised_paper":.0029676648878085438,"practical":.02}
    return {"primary":primary,"per_seed_arm":arm_metrics,"seed_order":seed_order,"fixed26_differences":list(map(float,differences(fixed))),
            "fixed26_mean":float(mean(differences(fixed))),
            "article_omission_means":{label:{a:float(mean(differences([b for b in members if a!=b]))) for a in members}
                                      for label,members in (("from28",ids),("from26",fixed))}}

if __name__=="__main__":
    rows,articles=reference()
    assert abs(critical()-2.570581835636314)<1e-12
    assert decide(-2*M,-.000001,Fraction.from_float(-M))=="eligible_for_separate_matched_classical_followup"
    assert decide(-2*M,0,Fraction.from_float(-M))=="uncertain_at_M"
    assert decide(-M,.001,Fraction(0))=="uncertain_at_M"
    assert decide(math.nextafter(-M,math.inf),.001,Fraction(0))=="excludes_gain_of_M_at_this_dose"
    assert paired_summary([0]*6)["decision"]=="excludes_gain_of_M_at_this_dose"
    s={i:{"ordinary_kd":{a["id"]:9*a["owned"] for a in articles},
          "row_l2_sparse_r1":{a["id"]:9*a["owned"]+a["owned"]*(i-3)/1024 for a in articles}} for i in range(6)}
    out=evaluate(list(s),s,articles)
    assert out["primary"]["differences_nats"]==[(i-3)/1024 for i in s]
    assert out["primary"]["sd"]>0 and all(v==out["primary"]["mean"] for v in out["article_omission_means"]["from28"].values())
    print(json.dumps(dict(fit_owners=sum(r["owned_targets"] for r in rows),eval_owners=sum(a["owned"] for a in articles),
                          t975_df5=critical(),synthetic_decision=out["primary"]["decision"],scope="synthetic")))
