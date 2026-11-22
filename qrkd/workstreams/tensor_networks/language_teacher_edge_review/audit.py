"""Score-blind fixed-rule replay from six original teacher-geometry return arrays."""
import argparse
from decimal import Decimal as D
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import subprocess

ROOT=Path(__file__).resolve().parents[3]
RAW="7791c2e"
RULE="65f56b320dc9d76cb57e0fbd2b947b96ece882c3"
FOLDER="handoff/language-minilm-v1/peer/w2-pred-geom-pre/"
BATCH=(10,34,52,73,94,115)
MISSING=((0,2),(0,3),(1,3))
BASE=((0,1),(1,2),(0,1),(2,3))


def read(ref,path):
    return subprocess.check_output(["git","show",ref+":"+path],cwd=ROOT)


def key(edge):
    return "".join(str(x) for x in edge)


def evaluate(r1,js):
    assert r1.keys()==js.keys()==set(combinations(range(4),2))
    assert all(x.is_finite() and 0<=x<=1 for x in r1.values())
    assert all(x.is_finite() and 0<=x<=D(2).ln() for x in js.values())
    extreme=max(r1[e] for e in MISSING)
    ties=sorted(e for e in MISSING if r1[e]==extreme)
    choice=ties[0]
    proposed=(BASE[0],BASE[1],choice,BASE[3])
    old=sum(js[e] for e in BASE);new=sum(js[e] for e in proposed)
    # Independent identity for the only allowed changed occurrence.
    change=new-old
    assert abs(change-(js[choice]-js[(0,1)]))<D("1e-24")
    avg=sum(js[e] for e in MISSING)/3
    return {"max_teacher_tie_set":[key(e) for e in ties],"chosen_missing":key(choice),
            "old_slots":list(map(key,BASE)),"new_slots":list(map(key,proposed)),"old_JS_sum":old,"new_JS_sum":new,
            "absolute_change":change,"relative_change":change/old if old else None,"strict_increase":new>old,
            "chosen_JS":js[choice],"missing_JS_mean":avg,"chosen_at_least_mean":js[choice]*3>=sum(js[e] for e in MISSING)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    rule=read(RULE,"research/protocols/W2-TEACHER-EDGE-screen.json"); spec=json.loads(rule);assert spec["id"]=="W2-TEACHER-EDGE-PRE"
    archive=json.loads(read(RAW,FOLDER+"EXECUTION.json"))["local_file_inventory"]
    summary=json.loads(read(RAW,FOLDER+"result.json"),parse_float=D)
    assert summary["batch_indices"]==list(BATCH) and summary["full_vocab_temperature"]==2 and summary["natural_logarithms"]
    order=list(map(tuple,summary["edge_order"]));assert order==list(combinations(range(4),2))
    rows=[]
    for i in BATCH:
        name=f"batch-{i:03d}.json";data=read(RAW,FOLDER+name);hh=sha256(data).hexdigest()
        assert archive[name]=={"sha256":hh,"bytes":len(data)}
        v=json.loads(data,parse_float=D);assert v["batch_index"]==i and len(v["identity"]["keys"])==4
        out=evaluate(dict(zip(order,v["dissimilarities"]["native_r1"],strict=True)),dict(zip(order,v["js_nats"],strict=True)))
        rows.append({"batch":i,"source_sha256":hh,"teacher_logits_sha256":v["teacher_logits_sha256"],**out})
    relative=[r["relative_change"] for r in rows];mid=median(relative) if all(x is not None for x in relative) else None
    npos=sum(r["strict_increase"] for r in rows);nchoice=sum(r["chosen_at_least_mean"] for r in rows)
    # A tie among R1 donors chooses lexical 02; a JS tie counts for >=mean but not for strict benefit.
    artificial={e:D(".25") for e in order};tied=evaluate(artificial,artificial)
    assert tied["chosen_missing"]=="02" and tied["max_teacher_tie_set"]==["02","03","13"] and not tied["strict_increase"] and tied["chosen_at_least_mean"]
    zeros=evaluate(artificial,{e:D(0) for e in order});assert zeros["relative_change"] is None
    qual=mid is not None and mid>=D(".10") and npos>=4 and nchoice>=4
    result={"rule_commit":RULE,"rule_sha256":sha256(rule).hexdigest(),"raw_commit":subprocess.check_output(["git","rev-parse",RAW],cwd=ROOT,text=True).strip(),
            "evidence":"independent only original six fitting arrays, prior to consulting classical screen results",
            "cases":rows,"median_relative_increase":mid,"strict_increases":npos,"chosen_at_least_missing_mean":nchoice,
            "zero_denominators":sum(x is None for x in relative),"tied_teacher_maxima":sum(len(r["max_teacher_tie_set"])>1 for r in rows),
            "screen_qualifies_fitting_only":qual,"rank_tie_and_zero_denominator_fixtures":True,"model_calls":0,"new_scores":0}
    assert not a.output.exists()
    a.output.write_bytes((json.dumps(result,indent=2,default=lambda n:str(n))+"\n").encode())
    print(json.dumps({k:v for k,v in result.items() if k not in ("cases","evidence")},default=str))


if __name__=="__main__":
    main()
