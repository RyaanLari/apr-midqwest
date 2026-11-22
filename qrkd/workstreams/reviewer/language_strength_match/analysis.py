"""Compute frozen paired effects without reading any new evaluation data or running the model."""
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_coverage"))
from audit import CUSTODY,SENSITIVITY,UTILITY,BASE_PATH,MINI,contrast,git,totals
COVER="5621290eaf294dd8979b35c78acf3324fecfa80f:handoff/language-pair-coverage-v1/peer/trials/covered_trig_r1/endpoint-0127.json"


def comparison_rule(deltas, counts):
    with localcontext() as ctx:
        ctx.prec=100
        numerator=sum(deltas)
        denominator=sum(counts)
        assert denominator>0 and len(deltas)==len(counts)>1 and all(v>0 for v in counts)
        bound=Decimal(".02")*denominator
        signs=[numerator-x for x in deltas]
        if numerator>=bound and min(signs)>0:
            return "lower NLL with all-window R1 at matched initial aggregate gradient magnitude on this seed"
        if numerator<=-bound and max(signs)<0:
            return "lower NLL with first-window R1 at matched initial aggregate gradient magnitude on this seed"
        return "unresolved at the registered practical resolution"


def boundary_examples():
    p=Decimal(".02")
    z=Decimal(0)
    plus=comparison_rule([p]*28,[1]*28)
    minus=comparison_rule([-p]*28,[1]*28)
    zero_loo=comparison_rule([p*28]+[z]*27,[1]*28)
    inside=comparison_rule([p-Decimal("1e-18")]*28,[1]*28)
    assert plus.startswith("lower NLL with all-window") and minus.startswith("lower NLL with first-window")
    assert zero_loo==inside=="unresolved at the registered practical resolution"
    return {"inclusive_benefit_at_boundary":plus,"inclusive_reverse_at_boundary":minus,"zero_leave_one_out":zero_loo,"just_inside_band":inside}


def analyze(endpoint):
    custody=json.loads(git(CUSTODY))
    span=json.loads(git(SENSITIVITY))["ordered_sensitivity_ids"]
    owners={c["document_id"]:c["owned_targets"] for c in custody["cases"]}
    assert len(owners)==28 and sum(owners.values())==118080
    assert len(span)==26 and sum(owners[i] for i in span)==115741
    base={a:f"{UTILITY}:{BASE_PATH}/{a}/endpoint-0127.json" for a in ("ordinary_kd","candidate_trig_r1","registered_trig_r1")}
    base.update(covered_r1_lambda4=COVER,sparse_minilm=MINI)
    actual=totals(endpoint,custody)
    out={}
    all_decimal={}
    for name,loc in base.items():
        old=totals(json.loads(git(loc)),custody)
        with localcontext() as ctx:
            ctx.prec=100
            dd={k:Decimal.from_float(actual[k])-Decimal.from_float(old[k]) for k in owners}
        all_decimal[name]=list(dd.values())
        out[name]={}
        for key,ids in [("primary",list(owners)),("span_sensitivity",span)]:
            effect=contrast(ids,owners,actual,old,key=="primary")
            influence={k:math.fsum(actual[i]-old[i] for i in ids if i!=k)/(effect["owned"]-owners[k]) for k in ids}
            assert abs(min(influence.values())-effect["leave_one_article_out_range"][0])<1e-13
            assert abs(max(influence.values())-effect["leave_one_article_out_range"][1])<1e-13
            effect["leave_one_out_by_article"]=influence
            out[name][key]=effect
    kd=all_decimal["ordinary_kd"];ds=sum(kd)
    return {"registered_direction":"new sparse minus each historical reference","comparisons":out,
            "primary_decision":comparison_rule(all_decimal["covered_r1_lambda4"],list(owners.values())),
            "ordinary_kd_numeric_prerequisite":ds<=-Decimal(".02")*sum(owners.values()) and all(ds-x<0 for x in kd),
            "circuit_utility":"requires appropriately matched classical control and new-seed confirmation even if the KD condition passes",
            "boundary_fixtures":boundary_examples()}
