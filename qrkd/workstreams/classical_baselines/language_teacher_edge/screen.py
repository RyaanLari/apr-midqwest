"""Replay one frozen native auxiliary-edge nomination on six compact records."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import subprocess

SOURCE="7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4"
PATH="handoff/language-minilm-v1/peer/w2-pred-geom-pre/result.json"
SOURCE_SHA="6a7b6358827a8df4fba1bf8b50ed29ee08ec3417989e5213c8201b10ce134406"
FREEZE="dbe0a933cb409dff28023c4a718e5a5fa0365168"
BATCHES=(10,34,52,73,94,115)
EDGES=tuple(combinations(range(4),2))
NATIVE=((0,1),(1,2),(0,1),(2,3))
MISSING=((0,2),(0,3),(1,3))


def choose(anchor_count,teacher_dissimilarity):
    """Use the prospective teacher-only rule with no numerical tolerance on ties."""
    if type(anchor_count) is not int or not 0<=anchor_count<=4:
        raise ValueError("Expected no more than four eligible native predictors")
    native=tuple((i,j) for i,j in NATIVE if j<anchor_count)
    missing=tuple(edge for edge in MISSING if edge[1]<anchor_count and edge not in native)
    if not missing or native.count((0,1))<2:
        return native,None,missing
    if any(not math.isfinite(teacher_dissimilarity[e]) or not 0<=teacher_dissimilarity[e]<=1 for e in missing):
        raise ValueError("Teacher selection sees an invalid native R1 distance")
    selected=min(missing,key=lambda edge:(-teacher_dissimilarity[edge],edge))
    return (*native[:2],selected,*native[3:]),selected,missing


def ranks(values):
    ranks=[0.0]*len(values)
    by_value=sorted(enumerate(values),key=lambda a:a[1])
    start=0
    while start<len(by_value):
        stop=start+1
        while stop<len(by_value) and by_value[stop][1]-by_value[start][1]<=1e-12:
            stop+=1
        for index,_ in by_value[start:stop]:
            ranks[index]=(start+stop+1)/2
        start=stop
    return ranks


def agreement(sequence,distance_table,js_table):
    x=ranks([distance_table[e] for e in sequence])
    y=ranks([js_table[e] for e in sequence])
    mid=(len(x)+1)/2
    a=math.fsum((v-mid)**2 for v in x)
    b=math.fsum((v-mid)**2 for v in y)
    diff=math.fsum((p-q)**2 for p,q in zip(x,y,strict=True))
    value=(a+b-diff)/(2*math.sqrt(a*b)) if a and b else None
    return dict(rho=value,native_r1_midranks=x,teacher_js_midranks=y)


def by_window(raw):
    b=raw["batch_index"]
    r1=dict(zip(EDGES,raw["dissimilarities"]["native_r1"],strict=True))
    js=dict(zip(EDGES,raw["js_nats"],strict=True))
    if any(not math.isfinite(v) or not 0<=v<=math.log(2) for v in js.values()):
        raise ValueError("Nonfinite or out-of-range teacher JS")
    identity=raw["identity"]
    assert identity["physical_row"]==0 and identity["positions"]==[63,84,105,126]
    candidate,chosen,missing=choose(len(identity["keys"]),r1)
    assert missing==MISSING and len(candidate)==len(NATIVE)==4 and chosen==candidate[2]
    require_six=agreement(EDGES,r1,js)
    old=agreement(NATIVE,r1,js)
    new=agreement(candidate,r1,js)
    a=math.fsum(js[e] for e in NATIVE)
    btotal=math.fsum(js[e] for e in candidate)
    delta=btotal-a
    control=statistics.mean(js[e] for e in missing)
    rsorted=sorted((r1[e] for e in missing),reverse=True)
    return dict(batch_index=b,identity=identity,chosen_edge=chosen,old_occurrences=NATIVE,
                new_occurrences=candidate,old_total_js_nats=a,new_total_js_nats=btotal,delta_js_nats=delta,
                relative_change=delta/a if a>0 else None,native_duplicate_js_nats=js[(0,1)],
                chosen_edge_js_nats=js[chosen],window_mean_missing_js_nats=control,
                chosen_minus_missing_mean_nats=js[chosen]-control,mean_fixed_choice_replacement_total_nats=a-js[(0,1)]+control,
                missing_edge_values=[dict(edge=e,detached_native_r1_dissimilarity=r1[e],teacher_js_nats=js[e]) for e in missing],
                min_top_choice_margin=rsorted[0]-rsorted[1],
                old_occurrence_agreement=old,new_occurrence_agreement=new,all_six_agreement=require_six,
                delta_spearman=None if old["rho"] is None or new["rho"] is None else new["rho"]-old["rho"])


def gate(rows):
    if tuple(r["batch_index"] for r in rows)!=BATCHES:
        return {"pass_":False,"reason":"not all six registered windows in order"}
    quantities=("old_total_js_nats","new_total_js_nats","relative_change","chosen_edge_js_nats","window_mean_missing_js_nats")
    if any(r["old_total_js_nats"]<=0 or any(r[k] is None or not math.isfinite(r[k]) for k in quantities) for r in rows):
        return {"pass_":False,"reason":"zero or nonfinite native sum or comparison"}
    median=statistics.median(r["relative_change"] for r in rows)
    positive=sum(r["new_total_js_nats"]>r["old_total_js_nats"] for r in rows)
    select=sum(r["chosen_edge_js_nats"]>=r["window_mean_missing_js_nats"] for r in rows)
    checks={"median_relative_increase_at_least_10_percent":median>=.10,
            "strict_js_increase_in_at_least_four":positive>=4,
            "chosen_js_at_least_missing_mean_in_at_least_four":select>=4}
    return dict(pass_=all(checks.values()),component_pass=checks,median_relative_increase=median,
                strict_positive_windows=positive,chosen_at_least_missing_mean_windows=select)


def source(repo):
    bb=subprocess.check_output(["git","-C",str(repo),"show",f"{SOURCE}:{PATH}"])
    assert hashlib.sha256(bb).hexdigest()==SOURCE_SHA
    raw=json.loads(bb)
    assert raw["full_vocab_temperature"]==2 and raw["natural_logarithms"]
    assert tuple(map(tuple,raw["edge_order"]))==EDGES and tuple(raw["batch_indices"])==BATCHES
    assert raw["head_calls"]==6 and raw["optimizer_updates"]==raw["next_token_labels_opened"]==raw["development_scores"]==0
    return raw


def record(repo):
    raw=source(repo)
    rows=[by_window(x) for x in raw["distance_rows"]]
    assert tuple(r["batch_index"] for r in rows)==BATCHES
    assert len({r["identity"]["keys"][0]["document_id"] for r in rows})==6
    for u,v,w in zip(rows,raw["rank_statistics"]["native_duplicate_occurrences"]["correlations"],
                       raw["rank_statistics"]["all_unique_edges"]["correlations"],strict=True):
        for x,original in ((u["old_occurrence_agreement"],v),(u["all_six_agreement"],w)):
            assert x["native_r1_midranks"]==original["rank_vectors"]["native_r1"]
            assert x["teacher_js_midranks"]==original["js_ranks"]
            if x["rho"] is not None:
                assert math.isclose(x["rho"],original["rank_spearman"]["native_r1"],rel_tol=0,abs_tol=1e-12)
            else:
                assert original["rank_spearman"]["native_r1"] is None
    counts=Counter(tuple(r["chosen_edge"]) for r in rows)
    def mean(values):
        values=list(values)
        return None if any(v is None for v in values) else statistics.mean(values)
    means={k:mean(r[k] for r in rows) for k in
           ("old_total_js_nats","new_total_js_nats","delta_js_nats","relative_change","native_duplicate_js_nats",
            "chosen_edge_js_nats","window_mean_missing_js_nats","chosen_minus_missing_mean_nats",
            "mean_fixed_choice_replacement_total_nats","delta_spearman")}
    means.update({k:mean(r[k]["rho"] for r in rows) for k in
                  ("old_occurrence_agreement","new_occurrence_agreement","all_six_agreement")})
    decision=gate(rows)
    return dict(protocol_commit=FREEZE,field_commit=SOURCE,source_file=PATH,source_sha256=SOURCE_SHA,
                scope="six historical fitting windows only; exploratory candidate nomination",teacher_logits_opened=0,
                model_calls=0,optimizer_updates=0,additional_scores=0,rows=rows,means=means,
                fixed_choice_each_missing_edge_descriptive_mean_js=[
                    dict(edge=e,mean_js=mean(cell["teacher_js_nats"] for r in rows for cell in r["missing_edge_values"] if cell["edge"]==e))
                    for e in MISSING],
                choice_histogram=[dict(edge=e,count=counts[e]) for e in MISSING],
                choice_entropy_nats=-math.fsum((v/len(rows))*math.log(v/len(rows)) for v in counts.values()),
                minimum_teacher_choice_margin=min(r["min_top_choice_margin"] for r in rows),
                decision=decision)


def smoke():
    teacher={(0,2):.25,(0,3):.25,(1,3):.1}
    assert choose(4,teacher)==(((0,1),(1,2),(0,2),(2,3)),(0,2),MISSING)
    assert choose(3,teacher)==(((0,1),(1,2),(0,2)),(0,2),((0,2),))
    assert choose(2,{})==(((0,1),(0,1)),None,())
    assert choose(1,{})==((),None,())
    assert math.isclose(agreement(NATIVE,{e:float(i) for i,e in enumerate(EDGES)},
                                  {e:float(i) for i,e in enumerate(EDGES)})["rho"],1)
    rows=[dict(batch_index=i,old_total_js_nats=1.,new_total_js_nats=1.1,relative_change=.10,
               chosen_edge_js_nats=.2,window_mean_missing_js_nats=.2) for i in BATCHES]
    assert gate(rows)["pass_"]
    zero=[{**r} for r in rows]
    zero[0].update(old_total_js_nats=0.,relative_change=None)
    assert not gate(zero)["pass_"]
    assert not gate(rows[::-1])["pass_"]
    fail=[{**r,"chosen_edge_js_nats":.15} for r in rows]
    assert not gate(fail)["pass_"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    smoke()
    out=record(args.repo.resolve())
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out["decision"],indent=2))


if __name__=="__main__":
    main()
