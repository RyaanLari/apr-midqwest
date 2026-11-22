"""Verify and reduce a sealed row-L2 result. Never construct a model or rescore data."""

import argparse
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(HERE.parent),str(HERE.parents[1]/"language_strength_match")]
from run_l2 import ARM,BAND,COEFFICIENT,EXECUTION,OWNERS,PLAN,TAPE,check_signal,need,sha
from native_fit import completed_prefix
from compare import EXCLUSIONS,digest,endpoint_stats,pruned_stats

LU="fcc2b6813c4474941a2841548f150e8861f69775"
LU_PEER="handoff/language-utility-v1/peer/"
LU_ARCHIVE="511b73f6ded9181ec9ea68aa9ad17a1bcd72c655d60e5d141381f152438522a5"
PLAN_BYTES="f3aa4eac6ff5dfa945215dee18e6523ca5995f0d5b5b5b40c049e55b86ab6315"
WITNESS_BYTES="837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
CPU_REF="be3c3b34bfd90121c2398ecb48a1357043f10746"
CPU_PATH="handoff/language-minilm-v1/peer/w2-l2-r1-pre/native/"
CPU_CAL_SHA="d55ac631f35b6c39d63b2a37f7cb6663f73ec0aa60c7b219c93e4c594bacec72"
CPU_INPUT_SHA="05e591fbfff469e12fe539993796346fd72eb7d78a06a04afa90cba5dee375d7"
CONTROLS={
 "ordinary_kd":(LU,LU_PEER+"trials/ordinary_kd/endpoint-0127.json",
                "53a4b6762891f6c7e885bdee0ce42317d4c29d4713ecef751f5484f27f88e50d",None),
 "registered_trig_r1":(LU,LU_PEER+"trials/registered_trig_r1/endpoint-0127.json",
                        "60df2a440b300c448c2d812289674fd668dbf9af252ec3f0015cfc4b3961e78c",None),
 "candidate_trig_r1":(LU,LU_PEER+"trials/candidate_trig_r1/endpoint-0127.json",
                       "1c3a39a179afb9c9147a85b5c16835a5f81dbdc9a6c584f14b1f8c6780d6fd35",None),
 "covered_trig_r1":("5621290eaf294dd8979b35c78acf3324fecfa80f",
                     "handoff/language-pair-coverage-v1/peer/trials/covered_trig_r1/endpoint-0127.json",
                     "3fd7775714ab9685bc40e688a3d5cfdbd59e0e6c3d0804016dd5d678303a2422",None),
 "causal_minilm":("60247d2890fbd111804587aaef48964ec46e4a77",
                   "handoff/language-minilm-v1/peer/recovery/native-recovery.zip",
                   "16544a4c81e49ecc56b4d48e436d28c965e75a7a78b210e6ec07a9213905ff91",
                   ("W2-MINILM1-RECOVERY-R1/causal_minilm/endpoint-0127.json",
                    "7cab6e3376d861bd57812f86271e58b13b90c4dda40059a560d6c7a9bed72403")),
}


def take(blob,hash_value):
    need(hashlib.sha256(blob).hexdigest()==hash_value,"Sealed result, checkout or comparator bytes differ.")
    return blob


def git_blob(ref,path,expected):
    return take(subprocess.check_output(["git","--no-optional-locks","-C",str(ROOT),"show",f"{ref}:{path}"]),expected)


def archive_member(blob,name,hash_value):
    with zipfile.ZipFile(io.BytesIO(blob)) as packed:
        return take(packed.read(name),hash_value)


def rows(blob):
    return [json.loads(line) for line in blob.splitlines()]


def documents():
    blob=git_blob(LU,LU_PEER+"native-analysis.zip",LU_ARCHIVE)
    plan=json.loads(archive_member(blob,"W2-LU1-R1/compiled-plan.json",PLAN_BYTES))
    need(digest(plan,ensure_ascii=True)==PLAN and plan["development"]["ownership_sha256"]==OWNERS,
         "Previously frozen 28-article plan changed.")
    docs=plan["development"]["articles"]
    need(len(docs)==28 and len({a["document_id"] for a in docs})==28
         and sum(d["owned_targets"] for d in docs)==118080 and
         sum(d["owned_targets"] for d in docs if d["document_id"] not in EXCLUSIONS)==115741,
         "Preregistered article populations differ.")
    return docs


def contrasts(candidate, reference, docs):
    import numpy as np
    ids=[d["document_id"] for d in docs]
    by_scope={"primary_28":ids,"fixed_span_26":[d for d in ids if d not in EXCLUSIONS]}
    out={}
    for scope,roster in by_scope.items():
        pooled=pruned_stats(candidate,reference,roster)
        n=np.array([candidate[d][0] for d in roster],dtype=np.int64)
        dif=np.array([candidate[d][1]-reference[d][1] for d in roster],dtype=np.float64)
        draw=np.random.Generator(np.random.PCG64(219837)).integers(0,len(roster),size=(10000,len(roster)))
        estimates=dif[draw].sum(1)/n[draw].sum(1)
        pooled["paired_article_percentile_95pct_nats"]={
            "bounds":np.percentile(estimates,[2.5,97.5],method="linear").tolist(),
            "draws":len(draw),"seed":219837,"rng":"PCG64","scope":"fixed trained seed, whole article pairs"}
        pooled["perplexity_ratio"]=math.exp(pooled["candidate_minus_control_nats"])
        pooled["per_article"]=[{"id":d,"owned_targets":int(k),"delta_nats_per_owned_target":float(v/k),
                    "nll_sum_difference":float(v),"sign":int(v>0)-int(v<0)} for d,k,v in zip(roster,n,dif,strict=True)]
        pooled["article_sign_counts"]={str(i):sum(x["sign"]==i for x in pooled["per_article"]) for i in (-1,0,1)}
        out[scope]=pooled
    return out


def objective_rows(trace,expected):
    durations=[]
    errors=[]
    peaks={"peak_allocated":[],"peak_reserved":[]}
    for row in trace:
        v=row["values"]
        obs=row["observation"]
        mask=expected[row["logical_step"]-1]
        n=row["owned_targets"]
        rel=v["relation"]
        support={k:rel[k] for k in ("keys","pairs","triples")}
        need(v["valid_targets"]==n and digest(support)==mask["relation_sha256"] and
             len(support["pairs"])==mask["pair_occurrences"] and set(rel["raw_losses"])=={"relation"},
             "Native relation occurrence identity changed.")
        scalar=(.5*v["task_ce_sum"]+.5*v["kd_sum"])/n+COEFFICIENT*rel["raw_losses"]["relation"]
        error=abs(v["objective"]-scalar)
        need(math.isfinite(error) and error<=1e-6,"Returned full CE/KD/row-L2 objective does not reconstruct.")
        errors.append(error)
        seconds=obs["synchronized_native_step_s"]
        need(math.isfinite(seconds) and seconds>0,"Invalid native step timing.")
        durations.append(seconds)
        for key in peaks:
            size=obs["gpu_memory_bytes"][key]
            need(type(size) is int and size>=0,"Invalid GPU allocator peak.")
            peaks[key].append(size)
        before,after=obs["amp_before"],obs["amp_after"]
        need(before["scale"]==v["scale_before"] and after["scale"]==v["scale_after"] and
             obs["amp_found_inf"],"Native AMP observation is missing.")
        if obs["outcome"]=="amp_skip":
            need(not v["optimizer_applied"] and
                 after["scale"]==before["scale"]*before["backoff_factor"]<before["scale"]
                 and any(x>0 for _,x in obs["amp_found_inf"]),"AMP skip lacks actual native backoff evidence.")
        else:
            need(v["optimizer_applied"] is True and all(x==0 for _,x in obs["amp_found_inf"]),
                 "A retained scientific update lacks clean native AMP evidence.")
    return {"maximum_objective_residual":max(errors),"synchronized_fit_seconds":math.fsum(durations),
            "synchronized_step_median_seconds":statistics.median(durations),
            "peak_allocated_bytes":max(peaks["peak_allocated"]),"peak_reserved_bytes":max(peaks["peak_reserved"])}


def terminal(packed,gate_sha,outer):
    members=packed.namelist()
    need(len(members)==len(set(members)) and packed.testzip() is None,"Duplicate or corrupted native archive item.")
    prefix=EXECUTION+"/"
    def raw(relative):
        return packed.read(prefix+relative)
    def read(relative):
        return json.loads(raw(relative))
    gate=json.loads(take(raw("gate.json"),gate_sha))
    result=read("latest-run-status.json")
    status=result["status"]
    need(status in ("complete","ineligible") and result["execution_id"]==gate["execution_id"]==EXECUTION
         and result["gate_sha256"]==gate_sha and gate["fixed_coefficient"]==result["coefficient"]==COEFFICIENT,
         "Missing authorized closed row-L2 outcome.")
    wall=outer["elapsed_process_s"]
    need(outer["exit_code"]==0 and outer["job_active_processes_at_exit"]==0
         and outer["gate_sha256"]==gate_sha and outer.get("native_exit_status",status)==status
         and ("native_exit_status" in outer or outer.get("packet")==EXECUTION)
         and 0<result["whole_invocation_wall_s"]<=wall<=900 and not outer.get("hard_timeout",False),
         "No matching successful bounded outer process closure.")
    journal=rows(raw("budget.jsonl"))
    launch,closed=journal[0],journal[-1]
    need([x["event"] for x in journal].count("launch")==[x["event"] for x in journal].count("exit")==1
         and (launch["event"],closed["event"],closed["status"])==("launch","exit",status)
         and all(x["gate_sha256"]==gate_sha and x["segment"]==launch["segment"] for x in journal)
         and not closed["exceeded_allocation"] and 0<closed["total_charged_s"]<=wall,
         "Native process ledger did not close cleanly against the actual outer meter.")
    stamps=[datetime.fromisoformat(x["utc"]) for x in journal]
    need(stamps==sorted(stamps),"Native precharge timestamps are out of order.")
    witness_path=HERE.parents[1]/"language_utility"/"analysis"/"training-witness.json"
    witness=json.loads(take(witness_path.read_bytes(),WITNESS_BYTES))
    expected=witness["steps"]
    calibration=read("calibration.json")
    new_median,device_ok=check_signal(calibration,expected,"cuda")
    cpu=json.loads(git_blob(CPU_REF,CPU_PATH+"calibration.json",CPU_CAL_SHA))
    old_median,cpu_ok=check_signal(cpu,expected,"cpu")
    need(cpu_ok and gate["cpu_eligibility"]["calibration_sha256"]==CPU_CAL_SHA
         and gate["cpu_eligibility"]["input_sha256"]==CPU_INPUT_SHA and calibration["gate_sha256"]==gate_sha
         and calibration["compiled_plan_sha256"]==PLAN and calibration["physical_fit_only_target_presentations"]==1087
         and digest(rows(raw("calibration-anchors.jsonl")))==digest(calibration["anchors"]),
         "Both four-anchor calibration receipts and fit-only charges must remain intact.")
    provenance=read("provenance.json")
    hardware=provenance["actual_device"]
    owner=gate["owner"]["gpu"]
    need(all(hardware[k]==owner[k] for k in ("name","driver_version","memory.total","fingerprint_sha256"))
         and hardware["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU" and provenance["gate_sha256"]==gate_sha,
         "Native device identity differs.")
    elapsed=calibration["wall_s_synchronized"]
    need(math.isfinite(elapsed) and 0<elapsed<=wall,"Calibration clock differs.")
    info={"status":status,"gate_sha256":gate_sha,"platform":hardware,"seed":209837,"coefficient":COEFFICIENT,
          "scope":"same previously exposed development cohort, one fixed training seed",
          "calibration":{"cpu_median":old_median,"gpu_median":new_median,"band":BAND,"anchors":4,
                         "fit_only_target_presentations":1087,"synchronized_seconds":elapsed,
                         "gpu_ratios":calibration["decision"]["four_row_l2_to_base_ratios"]},
          "time_seconds":{"outer":wall,"native_process":result["whole_invocation_wall_s"],"native_ledger":closed["total_charged_s"]}}
    if status=="ineligible":
        need(not device_ok and len(journal)==2 and
             closed["attempted_updates"]==closed["evaluation_target_reserve"]==result["physical_fit_attempts"]==
             result["applied_updates"]==result["development_targets"]==0
             and not any(member.startswith(prefix+ARM+"/") for member in members),
             "Ineligible device report had unexpected fit or scorer activity.")
        return dict(info,physical_attempts=0,unique_applied_updates=0,scored_targets=0,comparisons=None)
    need(device_ok and math.isclose(result["cpu_median_ratio"],old_median,rel_tol=1e-12)
         and math.isclose(result["gpu_median_ratio"],new_median,rel_tol=1e-12),
         "A fit was judged complete without matching eligible strength.")
    docs=documents()
    charges=[x for x in journal if x["event"]=="update_attempt"]
    evals=[x for x in journal if x["event"]=="evaluation_attempt"]
    need(journal[1:-1]==charges+evals and len(evals)==28 and all(r["arm"]==ARM and r["logical_step"]==127
         and r["doc_id"]==d["document_id"] and r["owned_targets"]==d["owned_targets"]
         for r,d in zip(evals,docs,strict=True)), "Unexpected fit/scoring order, extra work or article roster.")
    trace=rows(raw(ARM+"/fit-attempts.jsonl"))
    count,owned,skips=completed_prefix(trace,charges,ARM,expected)
    metered_fit=objective_rows(trace,expected)
    fit=result["fit"]
    need((count,owned)==(127,32976) and len(charges)==closed["attempted_updates"]==fit["attempted_updates"]==127+skips
         and len(charges)<=131 and skips<4 and fit["amp_skipped_attempts"]==skips and
         fit["applied_updates"]==count and fit["owned_training_targets"]==owned
         and fit["scientific_pair_occurrences"]==sum(len(r["values"]["relation"]["pairs"]) for r in trace
                                                     if r["observation"]["outcome"]=="applied")==507
         and sum(r["owned_targets"] for r in trace)==fit["physical_fit_target_presentations"]
         and closed["evaluation_target_reserve"]==118080,"The native optimizer/evaluation workload differs.")
    identity=read("identity.json")
    need(identity["gate_sha256"]==gate_sha and identity["ownership_sha256"]==OWNERS and identity["plan_sha256"]==PLAN
         and identity["fit_tape_sha256"]==TAPE and identity["actual_device"]==hardware
         and identity["gpu_calibration_sha256"]==hashlib.sha256(raw("calibration.json")).hexdigest(),
         "The trained checkpoint was not tied to the admitted model, tape, device and evaluation plan.")
    endpoint=read(ARM+"/endpoint-0127.json")
    need(endpoint==fit["endpoint"] and read(ARM+"/complete.json")==fit,"Terminal endpoint and optimizer sidecars disagree.")
    for i,row in enumerate(endpoint["articles"]):
        need(read(ARM+f"/dev-step-0127/article-{i:02d}.json")==row,"Individual article sidecar differs.")
    new=endpoint_stats(endpoint,ARM,docs)
    scores={}
    for arm,(ref,path,hash_value,member) in CONTROLS.items():
        existing=git_blob(ref,path,hash_value)
        if member:
            existing=archive_member(existing,*member)
        existing=endpoint_stats(json.loads(existing),arm,docs)
        scores[arm]=contrasts(new,existing,docs)
    primary=scores["ordinary_kd"]["primary_28"]
    advance=primary["candidate_minus_control_nats"]<=-.02 and primary["leave_one_out_max"]<0
    fit_seconds=metered_fit["synchronized_fit_seconds"]
    score_s=[r["elapsed_wall_s"] for r in endpoint["articles"]]
    need(all(math.isfinite(t) and t>0 for t in score_s)
         and math.fsum(score_s)+fit_seconds+elapsed<=wall,"Native subphase time exceeds measured outer clock.")
    info["time_seconds"].update(synchronized_fit=fit_seconds,synchronized_article_evaluation=math.fsum(score_s))
    return dict(info,physical_attempts=len(charges),verified_amp_skips=skips,unique_applied_updates=count,
                fit_targets=owned,physical_fit_target_presentations=fit["physical_fit_target_presentations"],
                edges=507,scored_targets=118080,fit_observations=metered_fit,
                checkpoint_sha256=fit["checkpoint_sha256"],comparisons=scores,
                reaches_registered_next_comparison_trigger=advance,primary_control="ordinary_kd",
                direct_normalization_control="registered_trig_r1")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native-zip","outer","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("zip-sha256","outer-sha256","gate-sha256"):
        p.add_argument("--"+name,required=True)
    args=p.parse_args()
    outer=json.loads(take(args.outer.read_bytes(),args.outer_sha256))
    native=take(args.native_zip.read_bytes(),args.zip_sha256)
    with zipfile.ZipFile(io.BytesIO(native)) as packed:
        result=terminal(packed,args.gate_sha256,outer)
    result.update(native_zip_sha256=args.zip_sha256,measured_outer_sha256=args.outer_sha256)
    with args.output.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":result["status"],"audit_sha256":sha(args.output),"output":str(args.output)}))


if __name__=="__main__":
    main()
