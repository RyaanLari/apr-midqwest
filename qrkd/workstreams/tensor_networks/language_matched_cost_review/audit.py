"""Independent Decimal reaggregation of public immutable timing-only records for the five fixed-dose W2 arms."""
import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
RAW="4d6b6ce6f8828a2761f732a132f95cfdee8763e4"
AUTHOR="c77355704f6c5492ac02a7249458646059557b43"
DIR="workstreams/quantum_extensions/language_matched_cost/"
KIND={"lu":"utility","failed":"minilm","recovery":"minilm","cover":"pair-coverage"}
FILES={"lu":"native-analysis.zip","failed":"original-failure.zip","recovery":"recovery/native-recovery.zip","cover":"native-analysis.zip"}
M="causal_minilm";C="covered_trig_r1"
L=("registered_trig_r1","ordinary_kd","candidate_trig_r1")
ZERO=Decimal(0)


@lru_cache(maxsize=None)
def blob(ref):
    return subprocess.check_output(["git","show",ref],cwd=ROOT)


def get(path,version=RAW):
    return blob(version+":"+path)


def location(kind,suffix):
    return "handoff/language-"+KIND[kind]+"-v1/peer/"+suffix


@lru_cache(maxsize=None)
def zipped(kind):
    return ZipFile(BytesIO(get(location(kind,FILES[kind]))))


def member(kind,suffix):
    z=zipped(kind)
    key,=[v for v in z.namelist() if v.endswith("/"+suffix)]
    return z.read(key)


def record(raw):
    return json.loads(raw,parse_float=Decimal)


def lines(raw):
    return [record(r) for r in raw.splitlines()]


def verify_manifest():
    refs=record(get(DIR+"sources.json",AUTHOR))
    for k,meta in refs.items():
        normal,bang,inner=k.partition("!")
        raw=blob(normal)
        if bang:
            with ZipFile(BytesIO(raw)) as z:
                raw=z.read(inner)
        assert sha256(raw).hexdigest()==meta["sha256"] and len(raw)==meta["bytes"],k
    return len(refs)


def close(a,b):
    assert abs(Decimal(str(a))-Decimal(str(b)))<Decimal("0.000000001"),(a,b)


def describe(times):
    return {"n":len(times),"sum":sum(times,ZERO),"median":median(times) if times else None}


def measured_peaks(obs):
    entries=[r["gpu_memory"]["peak_bytes"] for r in obs if "gpu_memory" in r]
    return {"count":len(entries),**({k:max(x[k] for x in entries) for k in ("allocated","reserved")} if entries else {})}


def raw_timers():
    count=verify_manifest()
    budget={s:lines(get(location("lu","evidence/budget.jsonl")) if s=="lu" else member(s,"budget.jsonl")) for s in KIND}
    observer={s:record(get(location("lu","evidence/observer.json")) if s=="lu" else member(s,"observer.json")) for s in KIND}
    identity={s:record(member(s,"identity.json")) for s in KIND}
    assert {v["device"]["fingerprint_sha256"] for v in identity.values()}=={"e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"}
    processes={}; seen=set()
    for k,b in budget.items():
        first,last=b[0],b[-1];o=observer[k]
        assert first["event"]=="launch" and last["event"]=="exit" and o["job_active_processes_at_exit"]==0
        charged=[l for l in b if l["event"]=="update_attempt"]
        assert len(charged)==last["attempted_updates"]
        seen.add((o["started_utc"],o["finished_utc"]))
        processes[k]={"outer":o["elapsed_process_s"],"native":last["total_charged_s"],"charged_attempts":len(charged),
                       "exit_code":o["exit_code"],"utc":[o["started_utc"],o["finished_utc"]]}
    assert len(seen)==4 and [processes[k]["exit_code"] for k in KIND]==[0,1,0,0]
    all_journals={**{k:lines(member("lu",k+"/optimizer-steps.jsonl")) for k in L},
                  M:lines(member("recovery",M+"/optimizer-steps.jsonl")),C:lines(member("cover",C+"/optimizer-steps.jsonl"))}
    fail=lines(member("failed",M+"/optimizer-steps.jsonl"))
    replay_journal=lines(member("recovery","recovery-attempts.jsonl"))
    reconstructed=[r for r in replay_journal if r["use"]=="reconstruct_recorded_prefix"]
    advance=[r for r in replay_journal if r["use"]=="advance_retained_tape"]
    skipped=[r for r in advance if not r["values"]["optimizer_applied"]]
    applied=[r for r in advance if r["values"]["optimizer_applied"]]
    assert [r["step"] for r in fail]==list(range(1,46))
    assert [r["logical_step"] for r in reconstructed]==list(range(33,46)) and all(r["exact_recorded_scientific_trace_match"] for r in reconstructed)
    assert [r["logical_step"] for r in skipped]==[46] and [r["logical_step"] for r in applied]==list(range(46,128))
    # Verify the illustrated scientific trajectory's timer is assembled from all 45 old entries + 82 new entries.
    assert [r["wall_s"] for r in all_journals[M]]==[r["wall_s"] for r in fail]+[r["duration_wall_s"] for r in applied]
    for old,new in zip(fail[32:45],reconstructed,strict=True):
        assert old["values"]["valid_targets"]==new["native_physical_presentation_targets"] and new["values"]["optimizer_applied"]
    arms={};timings={};counts={};evaluations={}
    for name,rows in all_journals.items():
        k="lu" if name in L else ("recovery" if name==M else "cover")
        assert [r["step"] for r in rows]==list(range(1,128))
        vals=[r["values"] for r in rows]
        assert all(v["optimizer_applied"] for v in vals)
        ns=[v["valid_targets"] for v in vals];assert sum(ns)==32976 and rows[-1]["owned_so_far"]==32976
        counts[name]=ns;ts=[r["wall_s"] for r in rows];timings[name]=ts
        peri=[v["synchronized_complete_step_wall_s"] for v in vals if "synchronized_complete_step_wall_s" in v]
        terminal=get(location(k,("recovery/" if k=="recovery" else "")+"trials/"+name+"/complete.json"))
        # Extract only per-article elapsed times from the already existing endpoint.
        cli=[Decimal(x.decode()) for x in re.findall(rb'"elapsed_wall_s"\s*:\s*([0-9.eE+-]+)',terminal)]
        events=[l for l in budget[k] if l["event"]=="evaluation_attempt" and l["arm"]==name]
        assert len(cli)==len(events)==28 and all(v>0 for v in cli)
        assert {e["logical_step"] for e in events}=={127} and sum(e["owned_targets"] for e in events)==118080
        evaluations[name]=sum(cli)
        arms[name]={"useful":describe(ts),"inner":describe(peri),"article_elapsed":describe(cli),
                    "useful_plus_validation":sum(ts)+sum(cli),"target_count":sum(ns),
                    "allocator_peak":measured_peaks(vals),"ms_per_target":1000*sum(ts)/sum(ns)}
    assert len(set(tuple(v) for v in counts.values()))==1
    cutoff=min(sum(x) for x in timings.values())
    for k,ts in timings.items():
        n=0;elapsed=ZERO
        for dt in ts:
            if elapsed+dt>cutoff:break
            n+=1;elapsed+=dt
        arms[k]["prefix_at_shortest_observed"]={"steps":n,"owned_targets":sum(counts[k][:n])}
    original_charge=[q for q in budget["failed"] if q["event"]=="update_attempt"][-1]
    assert original_charge["logical_step"]==46 and original_charge["expected_owned_targets"]==256
    tail_ms=(datetime.fromisoformat(budget["failed"][-1]["utc"])-datetime.fromisoformat(original_charge["utc"])).total_seconds()
    linear=lambda rr:sum((r["duration_wall_s"] for r in rr),ZERO)
    presentations=lambda rr:sum(r["native_physical_presentation_targets"] for r in rr)
    pre_original=sum(r["wall_s"] for r in fail)
    unique=sum(timings[M]);physical=pre_original+linear(replay_journal)
    ancestry=sum(r["wall_s"] for r in fail[:32])+linear(reconstructed)+linear(applied)
    calibration=record(member("failed","calibration.json"));cal_s=calibration["synchronized_calibration_wall_s"]
    assert calibration["optimizer_updates"]==0 and len(calibration["anchors"])==4
    spent=processes["failed"]["outer"]+processes["recovery"]["outer"]
    minilm={"physical_attempts":len(fail)+1+len(replay_journal),"physical_applications":len(fail)+len(reconstructed)+len(applied),
            "presentations":sum(r["values"]["valid_targets"] for r in fail)+original_charge["expected_owned_targets"]+presentations(replay_journal),
            "known_timed_attempt_count":len(fail)+len(replay_journal),"canonical_unique":unique,"true_ancestry_updates":ancestry,
            "known_physical":physical,"failed_original_step_46_charge_to_exit_span_s":tail_ms,
            "replayed":{"count":len(reconstructed),"presentations":presentations(reconstructed),"seconds":linear(reconstructed)},
            "overflow_retry":{"count":len(skipped),"presentations":presentations(skipped),"seconds":linear(skipped)},
            "physical_allocator_peaks":measured_peaks([r["values"] for r in fail+replay_journal]),
            "calibration_s":cal_s,"two_process_outer":spent,
            "residual_including_failed_46":spent-physical-evaluations[M]-cal_s}
    proc_total=sum(p["outer"] for p in processes.values())
    residual={"lu":processes["lu"]["outer"]-sum(arms[k]["useful_plus_validation"] for k in L),
              "cover":processes["cover"]["outer"]-arms[C]["useful_plus_validation"]}
    return {"source_files_or_members_verified":count,"arms":arms,"processes":processes,"minilm":minilm,
            "residual":residual,"cutoff":cutoff,"total_distinct_process_wall":proc_total,
            "common_elapsed_quality_checkpoints":0}


def validate_author(ours):
    ref=record(get(DIR+"summary.json",AUTHOR))
    for k,r in ours["arms"].items():
        row=ref["methods"][k]
        for a,b in ((r["useful"]["sum"],row["synchronized_outer"]["sum_s"]),
                    (r["useful"]["median"],row["synchronized_outer"]["median_s"]),
                    (r["article_elapsed"]["sum"],row["article_evaluation"]["sum_s"]),
                    (r["useful_plus_validation"],row["attributed_unique_update_plus_evaluation_s"]),
                    (r["ms_per_target"],row["ms_per_target"])):
            close(a,b)
        assert r["inner"]["n"]==row["inner_complete"]["n"]
        if r["inner"]["n"]:close(r["inner"]["sum"],row["inner_complete"]["sum_s"])
        peaks=r["allocator_peak"]
        assert peaks["count"]==row["complete_step_gpu_peak_bytes"]["n"]
        assert all(v==row["complete_step_gpu_peak_bytes"][key] for key,v in peaks.items() if key!="count")
        assert r["prefix_at_shortest_observed"]=={"steps":ref["completed_at_descriptive_common_cutoff"][k]["completed_steps"],
                      "owned_targets":ref["completed_at_descriptive_common_cutoff"][k]["owned_targets"]}
    m=ours["minilm"];mr=ref["minilm"]
    for a,b in ((m["physical_attempts"],mr["all_physical_attempts"]),(m["physical_applications"],mr["all_optimizer_applications"]),
                (m["presentations"],mr["charged_training_presentations"]),(m["known_physical"],mr["known_physical_update_wall_s"]),
                (m["true_ancestry_updates"],mr["retained_checkpoint_lineage_applied_s"]),(m["calibration_s"],mr["fit_calibration_separate"]["synchronized_s"]),
                (m["known_timed_attempt_count"],mr["individually_timed_attempts"]),(m["residual_including_failed_46"],mr["unassigned_outer_including_original_failure_s"]),
                (m["failed_original_step_46_charge_to_exit_span_s"],mr["original_failed_46"]["budget_attempt_to_native_exit_UTC_span_s"]),
                (ours["total_distinct_process_wall"],ref["total_deduplicated_outer_process_s"]),(ours["residual"]["lu"],ref["lu_joint_unassigned_outer_s"]),
                (ours["residual"]["cover"],ref["cover_unassigned_outer_s"])):
        close(a,b)
    for k,v in ours["processes"].items():
        r=ref["processes"]["mini_"+k if k in ("failed","recovery") else k]
        close(v["outer"],r["outer_s"]);close(v["native"],r["native_charged_s"])
        assert v["exit_code"]==r["exit_code"] and v["charged_attempts"]==r["charged_attempts"]
    assert m["physical_allocator_peaks"]=={"count":141,**{k:mr["complete_physical_timed_peak_bytes"][k] for k in ("allocated","reserved")}}
    assert m["two_process_outer"]>m["known_physical"]>m["true_ancestry_updates"]>m["canonical_unique"]
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    result=raw_timers();result["primary_claims_reproduced"]=validate_author(result)
    result["producer_commit"]=AUTHOR;result["raw_commit"]=RAW
    assert not a.output.exists()
    a.output.write_bytes((json.dumps(result,indent=2,default=lambda n:str(n) if isinstance(n,Decimal) else None)+"\n").encode())
