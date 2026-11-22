"""Join archived WikiText-2 quality and genuinely comparable resource clocks."""
import argparse
from datetime import datetime
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
FREEZE="d4bbb8cd70107b440f159cebadc2862048da6163"
SIGNED="d5ac883bb5c151f65d63c0f1510652158698cc48"
PRODUCER="c77355704f6c5492ac02a7249458646059557b43"
OLD="4d6b6ce6f8828a2761f732a132f95cfdee8763e4"
L2="5f3d8d31483eb36e3f1487450f6a8ef6c82acb47"
WARM_NATIVE="ad1ea402164e3f173fa5996db9108fa203407b22"
WARM_SEAL="5bff68805f375e990fb98f781de94644b2dc9c95"
WARM_REVIEW="af6514865f1c5feaa118992803d1952f8617c86c"
DEVICE="e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERSHIP="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
PREFIX="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
L2_PREFIX="handoff/language-minilm-v1/peer/w2-l2-r1-gpu/"
WARM_PREFIX="handoff/language-minilm-v1/peer/w2-warm-r1-suffix/"
REVIEW="workstreams/tensor_networks/language_matched_cost_review/"
COST_PRODUCER="workstreams/quantum_extensions/language_matched_cost/"
COLD=("registered_trig_r1","ordinary_kd","candidate_trig_r1","causal_minilm","covered_trig_r1")
COLD_PROMOTED=("causal_minilm","covered_trig_r1","row_l2_sparse_r1")
WARM=("warm_ordinary_kd","warm_sparse_r1_lambda4")
REMOVED={"wikitext2:dev:row3141","wikitext2:dev:row3266"}
DIMS=("weighted_nll","macro_nll","fixed26_weighted_nll","fixed26_macro_nll")
INVENTORY={}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def bound(ref,b,shape=None):
    digest=dict(sha256=sha(b),bytes=len(b))
    if shape is not None:
        assert digest==shape,(ref,digest,shape)
    INVENTORY[ref]=digest
    return b


@lru_cache(maxsize=None)
def git(ref):
    return bound(ref,subprocess.check_output(["git","-C",str(ROOT),"show",ref]))


def get(ref,path):
    return json.loads(git(f"{ref}:{path}"))


@lru_cache(maxsize=None)
def archive(ref):
    return ZipFile(BytesIO(git(ref)))


def byte_member(ref,shape):
    path,member=ref.split("!",1)
    return bound(ref,archive(path).read(member),shape)


def verify_close(a,b,how):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=2e-10),(a,b,how)


def stream(blob):
    return [json.loads(t) for t in blob.splitlines()]


def endpoint(arm,data,step):
    assert data["arm"]==arm and data["step"]==step
    rows=[]
    for a in data["articles"]:
        p=a["per_article"]
        single=p["documents"]
        assert len(single)==1 and single[0]["id"]==a["article_id"]
        n,l=p["valid_tokens"],p["total_nll"]
        assert type(n) is int and n>0 and math.isfinite(l) and l>0
        assert n==single[0]["owned_targets"]
        verify_close(l,single[0]["nll_sum"],"article score versus document subtotal rounding")
        assert a["dev_ids_sha256"]==OWNERSHIP and len(p["owned_key_sha256"])==64
        assert a["elapsed_wall_s"]>0
        verify_close(p["mean_nll"],l/n,arm)
        rows.append(dict(article=a["article_id"],owners=n,nll_sum=l,
                         owned_key_sha256=p["owned_key_sha256"],scoring_wall_s=a["elapsed_wall_s"],
                         numerical_evaluator=(p["attention_execution"],p["nll_precision"])))
    ids=[x["article"] for x in rows]
    assert len(ids)==len(set(ids))==28 and REMOVED.issubset(ids)
    assert sum(x["owners"] for x in rows)==data["owned_targets"]==118080
    assert sum(x["owners"] for x in rows if x["article"] not in REMOVED)==115741
    total=math.fsum(x["nll_sum"] for x in rows)
    nll=total/118080
    verify_close(nll,data["mean_nll"],arm)
    verify_close(total,data["nll_sum"],arm)
    verify_close(math.exp(nll),data["perplexity"],arm)
    return rows


def quality(rows):
    short=[r for r in rows if r["article"] not in REMOVED]
    def one(v):
        return (math.fsum(x["nll_sum"] for x in v)/sum(x["owners"] for x in v),
                statistics.mean(x["nll_sum"]/x["owners"] for x in v))
    nll,macro=one(rows)
    nll26,macro26=one(short)
    return dict(weighted_nll=nll,macro_nll=macro,perplexity=math.exp(nll),
                fixed26_weighted_nll=nll26,fixed26_macro_nll=macro26,
                evaluation_applied_seconds=math.fsum(x["scoring_wall_s"] for x in rows),
                scored_articles=len(rows),scored_tokens=sum(x["owners"] for x in rows),
                scored_targets_fixed26=sum(x["owners"] for x in short))


def sample_stats(seconds):
    assert len(seconds)==127 and all(math.isfinite(s) and s>0 for s in seconds)
    q=statistics.quantiles(seconds,n=10,method="inclusive")
    return dict(total_applied_s=math.fsum(seconds),median_step_s=statistics.median(seconds),
                p10_step_s=q[0],p90_step_s=q[-1],min_step_s=min(seconds),max_step_s=max(seconds))


def old_scope():
    signed_bytes=git(f"{SIGNED}:{REVIEW}measured.json")
    sign=get(SIGNED,REVIEW+"signoff.json")
    assert sha(signed_bytes)==sign["evidence_sha256"]=="764548612b1772787e73ec21e7d7d99abddf3571b4a408a0ad8ee751e37a35c9"
    assert sign["reviewed_commit"]==PRODUCER and sign["raw_source"]==OLD and sign["canonical_updates"]==635
    signed=json.loads(signed_bytes)
    producer=get(PRODUCER,COST_PRODUCER+"summary.json")
    assert producer["device"]["fingerprint_sha256"]==DEVICE and producer["fit_tape_sha256"]==TAPE
    bound_sources=get(PRODUCER,COST_PRODUCER+"sources.json")
    native={}
    endpoints={}
    coords={}
    outer={}
    inner={}
    physical={}
    fit_counts={}
    for arm in COLD:
        record=signed["arms"][arm]
        path=[p for p in bound_sources if p.endswith(f"/{arm}/optimizer-steps.jsonl") and "original-failure.zip" not in p]
        assert len(path)==1
        rows=stream(byte_member(path[0],bound_sources[path[0]]))
        assert [x["step"] for x in rows]==list(range(1,128))
        assert all(r["values"]["optimizer_applied"] for r in rows)
        counts=[r["values"]["valid_targets"] for r in rows]
        assert sum(counts)==32976 and rows[-1]["owned_so_far"]==32976
        fit_counts[arm]=counts
        outer[arm]=[r["wall_s"] for r in rows]
        # The signed five update totals are the canonical frontier coordinates.
        wall=float(record["useful"]["sum"])
        verify_close(math.fsum(outer[arm]),wall,arm)
        assert record["useful"]["n"]==record["inner"]["n"] or record["inner"]["n"]==0
        inner[arm]=[r["values"]["synchronized_complete_step_wall_s"] for r in rows
                    if "synchronized_complete_step_wall_s" in r["values"]]
        if inner[arm]:
            verify_close(math.fsum(inner[arm]),record["inner"]["sum"],arm)
        if arm in COLD[:3]:
            path=f"handoff/language-utility-v1/peer/trials/{arm}/endpoint-0127.json"
        elif arm=="causal_minilm":
            path="handoff/language-minilm-v1/peer/recovery/trials/causal_minilm/endpoint-0127.json"
        else:
            path=f"handoff/language-pair-coverage-v1/peer/trials/{arm}/endpoint-0127.json"
        bb=git(f"{OLD}:{path}")
        endpoints[arm]=sha(bb)
        native[arm]=endpoint(arm,json.loads(bb),127)
        metrics=quality(native[arm])
        verify_close(metrics["evaluation_applied_seconds"],record["article_elapsed"]["sum"],arm)
        peak=record["allocator_peak"]
        assert peak["count"] in (0,127)
        coords[arm]=dict(**metrics,applied_updates=127,fit_targets=32976,applied_outer_s=wall,
                         inner_applied_s=float(record["inner"]["sum"]) if inner[arm] else None,
                         peak_allocated_bytes=peak.get("allocated"),peak_reserved_bytes=peak.get("reserved"),
                         allocator_all_applied_updates_observed=peak["count"]==127)
    assert len({tuple(c) for c in fit_counts.values()})==1
    assert sign["arms_with_scored_checkpoint_at_shortest_observed_useful_clock"]==1
    return coords,native,endpoints,outer,inner,fit_counts["ordinary_kd"],signed,producer


def row_l2(expected_hashes,targets,reference):
    complete=get(L2,L2_PREFIX+"COMPLETE.json")
    def read(name):
        return bound(f"{L2}:{L2_PREFIX}{name}",git(f"{L2}:{L2_PREFIX}{name}"),complete["payload"][name])
    status=json.loads(read("latest-run-status.json"))
    crosscheck=json.loads(read("CROSSCHECK.json"))
    native=json.loads(read("NATIVE-ANALYSIS.json"))
    assert native["actual_device"]["fingerprint_sha256"]==DEVICE
    pair=crosscheck["pairing"]
    assert pair["seed"]==209837 and pair["fit_tape_sha256"]==TAPE and pair["validation_ownership_sha256"]==OWNERSHIP
    assert pair["initial_student_sha256"]==reference["initial_student_sha256"]
    assert pair["owned_targets_match_each_logical_step_in_every_control"]
    assert pair["per_article_identity_denominators_and_owner_keys_match_all_arms"]
    assert all(pair["endpoint_file_sha256_by_arm"][k]==v for k,v in expected_hashes.items())
    e=read("endpoint-0127.json")
    arm="row_l2_sparse_r1"
    assert sha(e)==pair["endpoint_file_sha256_by_arm"][arm]
    outcome=endpoint(arm,json.loads(e),127)
    fit=status["fit"]
    assert fit["applied_updates"]==fit["attempted_updates"]==127 and fit["amp_skipped_attempts"]==0
    assert fit["owned_training_targets"]==fit["physical_fit_target_presentations"]==sum(targets)==32976
    attempts=stream(read("fit-attempts.jsonl"))
    assert [a["logical_step"] for a in attempts]==list(range(1,128))
    assert [a["owned_targets"] for a in attempts]==targets
    assert all(a["observation"]["outcome"]=="applied" and a["values"]["optimizer_applied"] for a in attempts)
    times=[r["observation"]["synchronized_native_step_s"] for r in attempts]
    verify_close(math.fsum(times),fit["synchronized_native_step_wall_s_sum"],arm)
    peaks={key:max(x["observation"]["gpu_memory_bytes"][key] for x in attempts)
           for key in ("peak_allocated","peak_reserved")}
    assert peaks==fit["max_gpu_bytes"]
    overlap=json.loads(read("TIMING-OVERLAP.json"))
    date=datetime.fromisoformat
    observed=(min(date(overlap["gpu_finish_utc"]),date(overlap["warm_finish_utc"]))-
              max(date(overlap["gpu_start_utc"]),date(overlap["warm_start_utc"]))).total_seconds()
    verify_close(observed,overlap["wall_clock_overlap_s"],arm)
    metrics=dict(**quality(outcome),applied_updates=127,fit_targets=32976,
                 applied_outer_s=None,inner_applied_s=math.fsum(times),
                 peak_allocated_bytes=peaks["peak_allocated"],peak_reserved_bytes=peaks["peak_reserved"],
                 allocator_all_applied_updates_observed=True)
    first_nonoverlap=sum(r["event"]=="update_attempt" and date(r["utc"])<date(overlap["overlap_end_utc"])
                         for r in stream(read("budget.jsonl")))
    envelope=dict(outer_s=complete["outer_wall_s"],native_s=native["native_wall_s"],
                  fit_only_calibration_s=status["calibration_wall_s"],calibration_anchor_count=status["calibration_anchors"],
                  observed_overlap=overlap,update_attempts_started_before_cpu_overlap_end=first_nonoverlap,
                  before_overlap_step_timer_scope="charge start only; full intervals not reclassified")
    return metrics,outcome,times,envelope


def warm_scope(prefix_seconds):
    sealed=get(WARM_SEAL,WARM_PREFIX+"COMPLETE.json")
    warm_review=get(WARM_REVIEW,"workstreams/experiments/language_warm_suffix/analysis/EVIDENCE.json")
    index_json=f"{WARM_NATIVE}:{WARM_PREFIX}NATIVE-FILES.json"
    zip_ref=f"{WARM_NATIVE}:{WARM_PREFIX}native-analysis.zip"
    index=json.loads(bound(index_json,git(index_json),sealed["payload"]["NATIVE-FILES.json"]))
    assert warm_review["native_return"]==sealed["native_archive_commit"]==WARM_NATIVE
    zipped=bound(zip_ref,git(zip_ref),sealed["payload"]["native-analysis.zip"])
    assert sha(zipped)==index["zip_sha256"]==warm_review["native_archive_sha256"]
    def m(path):
        key="W2-WARM-R1-SUFFIX/"+path
        return byte_member(zip_ref+"!"+key,index["members"][key])
    ident=json.loads(m("identity.json"))
    assert ident["source_checkpoint_sha256"]==PREFIX and ident["prefix_sha256"]==TAPE
    assert ident["device"]["fingerprint_sha256"]==DEVICE and ident["development_ownership_sha256"]==OWNERSHIP
    assert ident["seed"]==209837
    assert ident["source_student_tensor_sha256"]=="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"
    arms={}
    endpoints={}
    traces={}
    tape={}
    restores={}
    restores_and_eval={}
    for arm in WARM:
        complete=json.loads(m(f"{arm}/complete.json"))
        e=json.loads(m(f"{arm}/endpoint-0254.json"))
        assert e==complete["endpoint"]
        restores[arm]=complete["source_restore_sha256"]
        endpoints[arm]=endpoint(arm,e,254)
        rows=stream(m(f"{arm}/fit-attempts.jsonl"))
        assert [r["logical_step"] for r in rows]==list(range(128,255))
        assert all(r["values"]["optimizer_applied"] and r["observation"]["outcome"]=="applied" for r in rows)
        assert complete["physical_suffix_attempts"]==complete["applied_suffix_steps"]==127
        assert complete["verified_amp_skips"]==0
        tape[arm]=[(r["batch_sha256"],r["owned_targets"]) for r in rows]
        assert sum(x[1] for x in tape[arm])==complete["owned_suffix_targets"]==32779
        assert complete["source_owned_targets"]==32976 and complete["cumulative_owned_targets"]==65755
        times=[r["observation"]["synchronized_native_step_s"] for r in rows]
        traces[arm]=times
        verify_close(math.fsum(times),complete["synchronized_fit_wall_s_sum"],arm)
        peak={d:max(x["observation"]["allocator_peak_bytes"][d] for x in rows) for d in ("allocated","reserved")}
        assert peak==complete["peak_gpu_memory_bytes"]
        q=quality(endpoints[arm])
        verify_close(q["evaluation_applied_seconds"],complete["synchronized_article_wall_s_sum"],arm)
        arms[arm]=dict(**q,applied_updates=127,fit_targets=32779,cumulative_targets=65755,
                       synchronized_suffix_s=math.fsum(times),shared_prefix_applied_s=prefix_seconds,
                       cumulative_useful_seconds_if_single_branch=prefix_seconds+math.fsum(times),
                       peak_allocated_bytes=peak["allocated"],peak_reserved_bytes=peak["reserved"],
                       allocator_all_applied_updates_observed=True,whole_arm_s=complete["whole_arm_wall_s"])
        restores_and_eval[arm]=dict(restore_s=complete["restore_wall_s"],whole_evaluator_s=complete["whole_scoring_wall_s"],
                                    whole_arm_s=complete["whole_arm_wall_s"])
    assert len(set(restores.values()))==1 and tape[WARM[0]]==tape[WARM[1]]
    outsum=math.fsum(a["synchronized_suffix_s"] for a in arms.values())
    report=dict(prefix_applied_measured_once_s=prefix_seconds,paired_suffix_both_applied_s=outsum,
                useful_training_total_deduped_s=prefix_seconds+outsum,prefix_uncharged_in_warm_process=True,
                measured_warm_outer_process_s=sealed["outer_wall_s"],whole_arm_subintervals=restores_and_eval,
                warm_shared_outer_residual_s=sealed["outer_wall_s"]-sum(x["whole_arm_s"] for x in arms.values()),
                shared_restore_digest=restores[WARM[0]],native_timing_scopes_separate_from_original_prefix=True,
                use_case="a shared ordinary prefix with two suffix branches; process summing does not attribute old shared LU1 overhead")
    return arms,endpoints,traces,report


def validate_same_owners(endpoints):
    maps=[[(r["article"],r["owners"],r["owned_key_sha256"],r["numerical_evaluator"]) for r in rows]
          for rows in endpoints.values()]
    assert all(v==maps[0] for v in maps)
    return dict(ordered_articles=len(maps[0]),same_counts_keys_and_evaluator=True,
                ownership_digest=OWNERSHIP,modes=sorted(set(tuple(x[3]) for x in maps[0])))


def pareto(rows,axes):
    included={}
    missing={}
    for arm,entry in rows.items():
        coords=[entry.get(d) for d in axes]
        absent=[key for key,x in zip(axes,coords,strict=True) if x is None or not math.isfinite(x)]
        if absent:
            missing[arm]=absent
        else:
            included[arm]=coords
    dominated={name:[] for name in included}
    for name,m in included.items():
        for other,o in included.items():
            if all(v<=w for v,w in zip(o,m,strict=True)) and any(v<w for v,w in zip(o,m,strict=True)):
                dominated[name].append(other)
    return dict(axes=axes,nondominated=[a for a,w in dominated.items() if not w],
                dominated_by=dominated,omitted=missing,coordinates=included)


def frontiers(rows,value_key):
    return {d:pareto(rows,(value_key,d)) for d in DIMS}


def warm_and_cold_memory(rows):
    walks={"allocated":("peak_allocated_bytes",),"reserved":("peak_reserved_bytes",),
           "joint":("peak_allocated_bytes","peak_reserved_bytes")}
    return {scope:{d:pareto(rows,(*m,d)) for d in DIMS} for scope,m in walks.items()}


def time_sensitivity(rows,times,reference):
    assert reference in times
    def arm_compare(xx):
        y=times[reference]
        paired=[a-b for a,b in zip(xx,y,strict=True)]
        q=statistics.quantiles(paired,n=10,method="inclusive")
        return dict(faster_paired_steps=sum(v<0 for v in paired),slower_paired_steps=sum(v>0 for v in paired),
                    same_paired_steps=sum(v==0 for v in paired),p10_step_difference_s=q[0],
                    median_step_difference_s=statistics.median(paired),p90_step_difference_s=q[-1],
                    signed_sum_difference_s=math.fsum(paired))
    band={}
    for ignore in (0,1,8):
        new={k:{**rows[k],"time_selected_steps":math.fsum(ts[ignore:])} for k,ts in times.items()}
        band[str(ignore)]=frontiers(new,"time_selected_steps")
    return dict(reference=reference,observed_step_clock_stats={k:sample_stats(v) for k,v in times.items()},
                paired_differences={k:arm_compare(v) for k,v in times.items() if k!=reference},
                remove_first_k_clocks_with_same_endpoint_not_equal_time=band)


def practical(rows):
    return {d:{"min":min(v[d] for v in rows.values()),"max":max(v[d] for v in rows.values()),
               "range":max(v[d] for v in rows.values())-min(v[d] for v in rows.values()),
               "all_within_0.02_of_observed_best":all(v[d]-min(k[d] for k in rows.values())<=.02 for v in rows.values())}
            for d in DIMS}


def smoke():
    test={"a":{"quality":1.,"wall":2.},"b":{"quality":2.,"wall":1.},
          "c":{"quality":2.,"wall":2.},"d":{"quality":1.,"wall":2.},"e":{"quality":0.,"wall":None}}
    r=pareto(test,("wall","quality"))
    assert r["nondominated"]==["a","b","d"] and r["dominated_by"]["c"]==["a","b","d"]
    assert r["omitted"]=={"e":["wall"]}


def run():
    smoke()
    cold,cd,ct,outer,inner,target,signed,origin=old_scope()
    l2= "row_l2_sparse_r1"
    cold[l2],cd[l2],inner[l2],l2_envelope=row_l2(ct,target,origin)
    warm,wd,w_times,shared=warm_scope(cold["ordinary_kd"]["applied_outer_s"])
    ownership=validate_same_owners({**cd,**wd})
    bare={k:cold[k] for k in COLD}
    instrumented={k:cold[k] for k in COLD_PROMOTED}
    cold_mem=warm_and_cold_memory(cold)
    warm_mem=warm_and_cold_memory(warm)
    process=dict(four_original_supervised_jobs_s=float(signed["total_distinct_process_wall"]),
                 earlier_five_processes=signed["processes"],original_minilm_recovery=signed["minilm"],
                 row_l2_process=l2_envelope,warm_process=shared)
    return dict(protocol=FREEZE,device_fingerprint_sha256=DEVICE,seed=209837,archive_sources=INVENTORY,
                exact_owner_check=ownership,cold=cold,warm=warm,
                cold_frontier_signed_outer=frontiers(cold,"applied_outer_s"),
                cold_frontier_inner_meter_sensitivity=frontiers(instrumented,"inner_applied_s"),
                cold_memory_frontiers=cold_mem,warm_frontiers_suffix=frontiers(warm,"synchronized_suffix_s"),
                warm_memory_frontiers=warm_mem,warm_paths_shared_prefix=shared,process_envelopes=process,
                timing_variability=dict(
                    cold_outer=time_sensitivity(bare,outer,"ordinary_kd"),
                    cold_inner_meter_sensitivity=time_sensitivity(instrumented,{k:inner[k] for k in COLD_PROMOTED},"covered_trig_r1"),
                    warm_suffix=time_sensitivity(warm,w_times,"warm_ordinary_kd")),
                practical_quality_spans={"cold_n6":practical(cold),"warm_n2":practical(warm)},
                missing_axes={"energy":None,"harmonized_per_arm_end_to_end":None,
                              "matched_time_quality_pairs":None,"hardware_advantage":None},
                new_model_calls=0,new_scores=0,local_accelerator_calls=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=run()
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for name in ("cold_frontier_signed_outer","cold_frontier_inner_meter_sensitivity","warm_frontiers_suffix"):
        print(name,{key:v["nondominated"] for key,v in result[name].items()})
