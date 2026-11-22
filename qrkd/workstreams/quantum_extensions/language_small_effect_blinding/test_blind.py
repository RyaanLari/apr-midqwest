"""Synthetic direction, cap, identity and near-threshold controls, without pilot outcomes."""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from blind import ARMS, Invalid, PANEL, PUBLIC_FIELDS, REFERENCE_SHA, THRESHOLD_SHA, blind_release, canonical, dispersion, endpoint, known, lock, sha

HERE=Path(__file__).resolve().parent


def fails(fn):
    try:
        fn()
    except (Invalid,KeyError,ValueError):
        return
    raise AssertionError("Invalid synthetic input passed")


def fixture(ref,arm,change):
    records=[]
    for j,x in enumerate(ref["articles"]):
        val=(8+j/64+change)*x["owned"]
        doc={"id":x["id"],"owned_targets":x["owned"],"nll_sum":val}
        details={"total_nll":val,"mean_nll":val/x["owned"],"valid_tokens":x["owned"],"owned_key_sha256":x["keys"],
                 "documents":[doc],"nll_precision":"float64","attention_execution":"independent right-padded public causal rows"}
        records.append({"article_id":x["id"],"dev_ids_sha256":PANEL,"per_article":details})
    total=math.fsum(r["per_article"]["total_nll"] for r in records)
    return {"arm":arm,"step":127,"owned_targets":118080,"articles":records,"nll_sum":total,"mean_nll":total/118080}


def smoke(reference_raw, threshold_raw):
    r=known(reference_raw,REFERENCE_SHA)
    t=known(threshold_raw,THRESHOLD_SHA)
    assert len(t["thresholds"])==65
    ds=[Fraction(i-4,8192) for i in range(8)]
    a=fixture(r,ARMS[0],.125)
    pairs=[]
    for d in ds:
        b=fixture(r,ARMS[1],.125+float(d))
        px=endpoint(a,ARMS[0],r)
        py=endpoint(b,ARMS[1],r)
        assert (py-px)/118080==d
        pairs.append((px,py))
    expected=math.sqrt(float(sum((d-sum(ds)/8)**2 for d in ds)/7))
    assert dispersion(pairs)==expected
    assert dispersion([(y,x) for x,y in pairs])==expected
    assert dispersion([(x,y+Fraction(118080,2)) for x,y in pairs])==expected
    assert dispersion(pairs[::-1])==expected
    fails(lambda:dispersion(pairs[:7]))
    for code in ("missing","duplicate","reorder","owner","n","sum","negative","nan","masked-window"):
        corrupted=deepcopy(a); rows=corrupted["articles"]; z=rows[0]["per_article"]
        if code=="missing": rows.pop()
        if code=="duplicate": rows[2]=rows[0]
        if code=="reorder": rows[:2]=rows[1::-1]
        if code=="owner": z["owned_key_sha256"]="f"*64
        if code=="n": z["valid_tokens"]+=1
        if code=="sum": corrupted["nll_sum"]+=1e-4
        if code=="negative": z["total_nll"]=-1.
        if code=="nan": z["total_nll"]=float("nan")
        if code=="masked-window": z["documents"][0]["nll_sum"]+=.02
        fails(lambda: endpoint(corrupted,ARMS[0],r))
    fails(lambda: endpoint(a,ARMS[1],r))
    budget=dict(pilot_wall=900.,prior=737.7542274000589,other_reserved=0.)
    prov={"source_sha256":sha(b"fixture-code"),"escrow_sha256":sha(b"fixture-private-opaque")}
    released=blind_release(pairs,t,prov,budget)
    assert set(released)==PUBLIC_FIELDS and released["confirmation_n"]>=8
    assert blind_release([(y,x) for x,y in pairs],t,prov,budget)==released
    for row in t["thresholds"]:
        n,s=row["n"],row["pilot_s_ceiling"]
        assert lock(s,t,**budget)["confirmation_n"]==n
        upper=lock(math.nextafter(s,math.inf),t,**budget)
        assert upper["confirmation_n"]==(n+1 if n<72 else 0)
    ceiling=t["thresholds"][-1]["pilot_s_ceiling"]
    for limit,expected_n in ((10800,72),(10799,0)):
        b={**budget,"other_reserved":14400-budget["prior"]-budget["pilot_wall"]-limit}
        assert lock(ceiling,t,**b)["confirmation_n"]==expected_n
    assert lock(0,t,**budget)["empirical_zero_sd"] and lock(0,t,**budget)["confirmation_n"]==8
    assert lock(ceiling,t,**{**budget,"pilot_wall":1200.25})["confirmation_n"]==0
    for s in (-.0001,float("nan"),float("inf"),True):
        fails(lambda:lock(s,t,**budget))
    for corrupt in (reference_raw+b" ",threshold_raw+b" "):
        fails(lambda:known(corrupt,REFERENCE_SHA))
    return {"synthetic":True,"finite_boundary_cells":65,"fixed_articles":28,"mask_and_row_negative_cases":9,
            "global_arm_swap_and_constant_shift_invariance":True,"none_of_8_seed_effects_released":True,
            "zero_sd_and_budget_cases":True,"new_model_or_endpoint_access":False}


if __name__=="__main__":
    print(json.dumps(smoke((HERE/"reference.json").read_bytes(),Path(sys.argv[1]).read_bytes()),indent=2))
