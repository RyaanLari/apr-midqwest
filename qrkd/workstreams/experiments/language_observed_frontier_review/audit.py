"""Independently join released NLL statistics to the two signed clock scopes."""

import argparse
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[3]
PRODUCER="e162122897bb56ae0f227f4d46ca567428741c74"
PRODUCER_PATH="workstreams/classical_baselines/language_observed_frontier/result.json"
PRODUCER_SHA="2b131ffcb4a8194e4e78b267de8d06ebc0447a21ccf47ad51d8dad75e677f9f1"
SIGNED="5b8348acab92b88e06f6f2c7d3e9a8452ea063c3"
SIGNED_PATH="workstreams/tensor_networks/language_matched_cost_review/measured.json"
SIGNED_SHA="764548612b1772787e73ec21e7d7d99abddf3571b4a408a0ad8ee751e37a35c9"
FIVE_SOURCE="c77355704f6c5492ac02a7249458646059557b43"
FIVE_PATH="workstreams/quantum_extensions/language_matched_cost/"
L2="5f3d8d31483eb36e3f1487450f6a8ef6c82acb47"
L2_ARCHIVE="a27a55856d3b35e91195e847db1ca9f13fc92cbfb94ec48bf64451602583e659"
L2_PATH="handoff/language-minilm-v1/peer/w2-l2-r1-gpu/"
WARM="ad1ea402164e3f173fa5996db9108fa203407b22"
WARM_ARCHIVE="783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225"
WARM_PATH="handoff/language-minilm-v1/peer/w2-warm-r1-suffix/"
DEV="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
SUFFIX="cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b"
PREFIX="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
FIT="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
DEVICE="e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
EXCLUDE={"wikitext2:dev:row3141","wikitext2:dev:row3266"}
QUALITY=("weighted_nll","macro_nll","fixed26_weighted_nll","fixed26_macro_nll")
COLD=("registered_trig_r1","ordinary_kd","candidate_trig_r1","causal_minilm","covered_trig_r1","row_l2_sparse_r1")
PAIRED=("warm_ordinary_kd","warm_sparse_r1_lambda4")
OLD_ENDPOINTS={
 "registered_trig_r1":("fcc2b68:handoff/language-utility-v1/peer/trials/registered_trig_r1/endpoint-0127.json",
                         "60df2a440b300c448c2d812289674fd668dbf9af252ec3f0015cfc4b3961e78c"),
 "ordinary_kd":("fcc2b68:handoff/language-utility-v1/peer/trials/ordinary_kd/endpoint-0127.json",
                "53a4b6762891f6c7e885bdee0ce42317d4c29d4713ecef751f5484f27f88e50d"),
 "candidate_trig_r1":("fcc2b68:handoff/language-utility-v1/peer/trials/candidate_trig_r1/endpoint-0127.json",
                       "1c3a39a179afb9c9147a85b5c16835a5f81dbdc9a6c584f14b1f8c6780d6fd35"),
 "causal_minilm":("4d6b6ce:handoff/language-minilm-v1/peer/recovery/trials/causal_minilm/endpoint-0127.json",
                   "7cab6e3376d861bd57812f86271e58b13b90c4dda40059a560d6c7a9bed72403"),
 "covered_trig_r1":("5621290:handoff/language-pair-coverage-v1/peer/trials/covered_trig_r1/endpoint-0127.json",
                     "3fd7775714ab9685bc40e688a3d5cfdbd59e0e6c3d0804016dd5d678303a2422")}


def need(status,why):
    if not status:
        raise ValueError(why)


@lru_cache(maxsize=None)
def raw(ref):
    if "!" in ref:
        outer,inner=ref.split("!",1)
        with zipfile.ZipFile(BytesIO(raw(outer))) as pack:
            return pack.read(inner)
    return subprocess.check_output(["git","--no-optional-locks","-C",str(ROOT),"show",ref])


def get(ref,expected=None):
    data=raw(ref)
    if expected is not None:
        need(sha256(data).hexdigest()==expected,f"Unexpected original bytes at {ref}")
    return json.loads(data)


def sequence(data):
    return [json.loads(x) for x in data.splitlines()]


def digest(keys):
    return sha256(json.dumps(keys,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def score(arm,endpoint,step):
    need(endpoint["arm"]==arm and endpoint["step"]==step and endpoint["owned_targets"]==118080,
         "Unexpected arm, scientific endpoint or ownership denominator.")
    order=[]
    owners=[]
    for one in endpoint["articles"]:
        doc=one["article_id"]
        val=one["per_article"]
        n=val["valid_tokens"]
        keys=[(doc,i) for i in range(1,n+1)]
        observed=(doc,n,val["owned_key_sha256"],val["attention_execution"],val["nll_precision"])
        need(one["dev_ids_sha256"]==DEV and observed[2]==digest(keys) and observed[4]=="float64"
             and observed[3]=="independent right-padded public causal rows" and n>0
             and math.isfinite(val["total_nll"]),"Invalid native target owners or scorer semantics.")
        order.append((observed,Fraction(val["total_nll"])))
        owners.extend(keys)
    need(len(order)==28 and len({x[0][0] for x in order})==28 and len(owners)==len(set(owners))==118080
         and digest(owners)==DEV,"Wrong native article population.")
    kept=[q for q in order if q[0][0] not in EXCLUDE]
    need(len(kept)==26 and sum(meta[1] for meta,_ in kept)==115741,"Fixed two removals change the roster.")
    def aggregate(records):
        return (sum(v for _,v in records)/sum(meta[1] for meta,_ in records),
                sum(v/meta[1] for meta,v in records)/len(records))
    a,b=aggregate(order)+aggregate(kept),endpoint["mean_nll"]
    need(math.isclose(float(a[0]),b,rel_tol=1e-14),"Endpoint NLL does not reduce from original sufficient statistics.")
    return dict(zip(QUALITY,a,strict=True)),tuple(meta for meta,_ in order)


def membership(coordinates,names,axes):
    plotted={n:tuple(coordinates[n][a] for a in axes) for n in names
             if all(coordinates[n].get(a) is not None for a in axes)}
    remainder={}
    for entry,point in plotted.items():
        remainder[entry]=[rival for rival,other in plotted.items() if rival!=entry and
                          all(b<=a for a,b in zip(point,other,strict=True)) and
                          any(b<a for a,b in zip(point,other,strict=True))]
    return {"nondominated":[n for n in plotted if not remainder[n]],"dominated_by":remainder,
            "omitted":[n for n in names if n not in plotted]}


def clock_claims(pred,coords):
    scopes={"cold_frontier_signed_outer":(COLD,("applied_outer_s",)),
            "cold_frontier_inner_meter_sensitivity":(tuple(n for n in COLD if coords[n]["inner_applied_s"] is not None),
                                                     ("inner_applied_s",)),
            "warm_frontiers_suffix":(PAIRED,("suffix_s",))}
    audits={}
    for panel,(names,axes) in scopes.items():
        audits[panel]={d:membership(coords,names,axes+(d,)) for d in QUALITY}
        for d,val in audits[panel].items():
            original=pred[panel][d]
            need(set(val["nondominated"])==set(original["nondominated"])
                 and set(val["omitted"])==set(original["omitted"])
                 and {k:set(v) for k,v in val["dominated_by"].items()}==
                     {k:set(v) for k,v in original["dominated_by"].items()},f"Wrong observed time frontier: {panel}, {d}.")
    for panel,names in (("cold_memory_frontiers",COLD),("warm_memory_frontiers",PAIRED)):
        audits[panel]={}
        for resource,axes in (("allocated",("allocated",)),("reserved",("reserved",)),("joint",("allocated","reserved"))):
            check={d:membership(coords,names,axes+(d,)) for d in QUALITY}
            for dimension,val in check.items():
                prev=pred[panel][resource][dimension]
                need(set(prev["nondominated"])==set(val["nondominated"])
                     and set(prev["omitted"])==set(val["omitted"]),"Wrong observed memory frontier.")
            audits[panel][resource]=check
    return audits


def sensitivity(tables,names,base):
    result={}
    for removal in (1,8):
        coords={n:{**base[n],"after_drop":tables[n][0]-sum(tables[n][1][:removal])} for n in names}
        result[str(removal)]={q:membership(coords,names,("after_drop",q))["nondominated"] for q in QUALITY}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    pred=get(f"{PRODUCER}:{PRODUCER_PATH}",PRODUCER_SHA)
    signed=get(f"{SIGNED}:{SIGNED_PATH}",SIGNED_SHA)
    old_inputs=get(f"{FIVE_SOURCE}:{FIVE_PATH}sources.json")
    prior_identity=get(f"{FIVE_SOURCE}:{FIVE_PATH}summary.json")
    need(prior_identity["fit_tape_sha256"]==FIT and prior_identity["scientific_seed"]==209837
         and prior_identity["device"]["fingerprint_sha256"]==DEVICE,"Original five clock binding differs.")
    l2zip=f"{L2}:{L2_PATH}native-analysis.zip"
    warmzip=f"{WARM}:{WARM_PATH}native-analysis.zip"
    need(sha256(raw(l2zip)).hexdigest()==L2_ARCHIVE and sha256(raw(warmzip)).hexdigest()==WARM_ARCHIVE,
         "New later original native ZIPs differ.")
    l2base=l2zip+"!W2-L2-R1/"
    wbase=warmzip+"!W2-WARM-R1-SUFFIX/"
    coords={}
    owner=[]
    out_clocks={}
    inner_clocks={}
    warm_clocks={}
    l2identity=get(l2base+"identity.json")
    warmidentity=get(wbase+"identity.json")
    need(l2identity["fit_tape_sha256"]==FIT and l2identity["ownership_sha256"]==DEV
         and l2identity["student_initialization_sha256"]==prior_identity["initial_student_sha256"]
         and warmidentity["source_checkpoint_sha256"]==PREFIX and warmidentity["suffix_sha256"]==SUFFIX
         and warmidentity["development_ownership_sha256"]==DEV and
         l2identity["actual_device"]["fingerprint_sha256"]==warmidentity["device"]["fingerprint_sha256"]==DEVICE,
         "Matched fitted tape, student, evaluation or device differs.")
    l2status=get(l2base+"latest-run-status.json")["fit"]
    l2trace=sequence(raw(l2base+"row_l2_sparse_r1/fit-attempts.jsonl"))
    need(len(l2trace)==l2status["applied_updates"]==127 and l2status["owned_training_targets"]==32976
         and all(x["observation"]["outcome"]=="applied" for x in l2trace),"Row-L2 scientific dose differs.")
    for n in COLD:
        endpoint=get(*OLD_ENDPOINTS[n]) if n in OLD_ENDPOINTS else get(l2base+n+"/endpoint-0127.json")
        q,keys=score(n,endpoint,127)
        owner.append(keys)
        if n in signed["arms"]:
            proof=signed["arms"][n]
            need(proof["useful"]["n"]==127 and proof["target_count"]==32976,"Old signed clock scope differs.")
            # Reuse accepted totals. Only the first eight update durations are needed for the omission sensitivity.
            ref,shape=next((k,v) for k,v in old_inputs.items() if k.endswith(f"/{n}/optimizer-steps.jsonl") and "original-failure.zip" not in k)
            data=raw(ref)
            need(len(data)==shape["bytes"] and sha256(data).hexdigest()==shape["sha256"],"Signed early clocks differ in bytes.")
            early=sequence(b"\n".join(data.splitlines()[:8]))
            out_clocks[n]=(Decimal(proof["useful"]["sum"]),[Decimal(str(x["wall_s"])) for x in early])
            peak=proof["allocator_peak"]
            if proof["inner"]["n"]:
                inner_clocks[n]=(Decimal(proof["inner"]["sum"]),
                    [Decimal(str(x["values"]["synchronized_complete_step_wall_s"])) for x in early])
            alloc,rs=peak.get("allocated"),peak.get("reserved")
        else:
            steps=[Decimal(str(x["observation"]["synchronized_native_step_s"])) for x in l2trace]
            need(abs(float(sum(steps))-l2status["synchronized_native_step_wall_s_sum"])<1e-12,
                 "New nested native timing scope differs.")
            inner_clocks[n]=(sum(steps),steps[:8])
            alloc,rs=l2status["max_gpu_bytes"]["peak_allocated"],l2status["max_gpu_bytes"]["peak_reserved"]
        coords[n]={**q,"applied_outer_s":out_clocks[n][0] if n in out_clocks else None,
                   "inner_applied_s":inner_clocks[n][0] if n in inner_clocks else None,
                   "allocated":alloc,"reserved":rs}
    restore=[]
    arm_wall={}
    for n in PAIRED:
        q,keys=score(n,get(wbase+n+"/endpoint-0254.json"),254)
        owner.append(keys)
        proof=get(wbase+n+"/complete.json")
        restore.append(get(wbase+n+"/restore.json"))
        rows=sequence(raw(wbase+n+"/fit-attempts.jsonl"))
        need(proof["applied_suffix_steps"]==len(rows)==127 and proof["owned_suffix_targets"]==32779
             and all(x["observation"]["outcome"]=="applied" for x in rows),"Warm fit dose or applied-only clock differs.")
        seconds=[Decimal(str(x["observation"]["synchronized_native_step_s"])) for x in rows]
        warm_clocks[n]=(sum(seconds),seconds[:8])
        need(abs(float(sum(seconds))-proof["synchronized_fit_wall_s_sum"])<1e-12,"Warm applied wall differs.")
        coords[n]={**q,"suffix_s":sum(seconds),**proof["peak_gpu_memory_bytes"]}
        arm_wall[n]=Decimal(str(proof["whole_arm_wall_s"]))
    need(all(k==owner[0] for k in owner) and restore[0]==restore[1] and restore[0]["source_checkpoint_sha256"]==PREFIX,
         "Original endpoints or paired restores do not identify the same owners/start.")
    verified=clock_claims(pred,coords)
    trimming={
        "cold_outer":sensitivity(out_clocks,tuple(out_clocks),coords),
        "cold_inner":sensitivity(inner_clocks,tuple(inner_clocks),coords),
        "warm":sensitivity(warm_clocks,PAIRED,coords)}
    need(set(trimming["cold_inner"]["1"]["weighted_nll"])=={"covered_trig_r1","row_l2_sparse_r1"}
         and trimming["warm"]["1"]["weighted_nll"]==trimming["warm"]["8"]["weighted_nll"]==["warm_ordinary_kd"]
         and all(set(x)=={"covered_trig_r1","registered_trig_r1","ordinary_kd"}
                 for table in trimming["cold_outer"].values() for x in table.values()),
         "Independent omission replay differs.")
    l2overlap=get(f"{L2}:{L2_PATH}TIMING-OVERLAP.json")
    start,stop=(datetime.fromisoformat(l2overlap[f"overlap_{x}_utc"]) for x in ("start","end"))
    charges=[datetime.fromisoformat(x["utc"]) for x in sequence(raw(l2base+"budget.jsonl")) if x["event"]=="update_attempt"]
    count=sum(start<=t<stop for t in charges)
    overlap_seconds=(stop-start).total_seconds()
    need(count==40 and len(charges)==127 and overlap_seconds==l2overlap["wall_clock_overlap_s"],
         "Row-L2 CPU0 overlap counting differs.")
    prior=out_clocks["ordinary_kd"][0]
    warm_outer=get(warmzip+"!W2-WARM-R1-SUFFIX-supervisor/observer.json")
    need(not warm_outer["competing_cpu_observation"]["conflicts"],"Warm process had a reported overlapping CPU load.")
    later=sum(v[0] for v in warm_clocks.values())
    cold_outer=sum(Decimal(x["outer"]) for x in signed["processes"].values())
    need(cold_outer==Decimal(signed["total_distinct_process_wall"]),"Old four distinct charged clocks disagree.")
    output={"producer_sha256":PRODUCER_SHA,"old_signed_clock_sha256":SIGNED_SHA,
       "all_equal_target_keys_and_evaluator":True,"owners":[28,118080],"fixed_span":[26,115741],
       "coordinates":{k:{f:float(x) if isinstance(x,(Fraction,Decimal)) else x for f,x in p.items()} for k,p in coords.items()},
       "verified_frontiers":verified,"first_1_and_8_clock_omission":trimming,
       "deduplicated_training_and_outer":{"prefix_useful":float(prior),"two_suffixes_useful":float(later),
          "all_three_segments_useful":float(prior+later),"warm_outer":warm_outer["elapsed_process_s"],
          "warm_outer_minus_two_arm_wall":float(Decimal(str(warm_outer["elapsed_process_s"]))-sum(arm_wall.values())),
          "old_four_distinct_process_outer":float(cold_outer),"historic_prefix_outer_is_unavailable":True},
       "row_l2_observed_host_overlap":{"seconds":overlap_seconds,"update_charges_starting_inside":count,
                     "scope":"CPU0 warm fitting-only probe with GPU training feeder CPU4, no causal clock correction"},
       "work_performed":{"accelerator_invocations":0,"model_invocations":0,"scoring_invocations":0}}
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"status":"complete","sha256":sha256(args.output.read_bytes()).hexdigest()}))


if __name__=="__main__":
    main()
