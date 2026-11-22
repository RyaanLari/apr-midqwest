"""Reconstruct both original warm endpoint trajectories and their one preregistered contrast."""
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

from check import PACK,REG,blob,info,tape,outcome,digest

SOURCE="8fb5c52f5ebe95ee172820e686a53c1315b18eb9:workstreams/reviewer/language_warm_suffix/PRELAUNCH_REVIEW.json"
WIT="090a4b3b51a7890a606375bcce0f3984be5d40ef:workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
ARMS=["warm_ordinary_kd","warm_sparse_r1_lambda4"]
def sha(x): return hashlib.sha256(x).hexdigest()

def check_arm(name,journal,charges,ev,endpoint,complete,expected,annotated,loader):
    i,skips,owned,pairs=0,0,0,0
    total_errors=[];total_times=[];peaks=[];zero_case=None
    coefficient=4. if name==ARMS[1] else 0.
    for charge,row in zip(charges,journal,strict=True):
        assert i<127 and skips<4 and i+skips<131
        window=annotated[i][0];n=sum(w["owned_targets"] for w in annotated[i]);step=128+i
        v,o=row["values"],row["observation"]
        assert charge["arm"]==name and charge["logical_step"]==row["logical_step"]==step
        assert charge["global_attempt"]==row["charged_global_attempt"] and row["physical_attempt_arm"]==i+skips+1
        assert row["owned_targets"]==v["valid_targets"]==charge["expected_owned_targets"]==n and row["batch_sha256"]==digest(expected[i])
        base=(.5*v["task_ce_sum"]+.5*v["kd_sum"])/n
        raw=0.
        if coefficient:
            a=v["relation"]
            assert a["keys"]==window["keys"] and a["pairs"]==window["pairs"]
            assert a["triples"]==[list(e) for e in ((0,1,2),(1,2,3)) if max(e)<len(window["keys"])]
            if a["pairs"]:
                assert set(a["raw_losses"])=={"relation"}
                raw=a["raw_losses"]["relation"]
                assert math.isfinite(raw) and raw>=0
            else:
                assert step==164 and not a["raw_losses"]
        else:
            assert v["relation"] is None
        total_errors.append(abs(v["objective"]-base-coefficient*raw))
        assert all(math.isfinite(x) for x in (base,raw,v["objective"]))
        assert o["amp_found_inf"] and o["adam_step_before"]==step-1 and o["synchronized_native_step_s"]>0
        assert v["scale_before"]==o["amp_before"]["scale"] and v["scale_after"]==o["amp_after"]["scale"]
        total_times.append(o["synchronized_native_step_s"]);peaks.append(o["allocator_peak_bytes"])
        if o["outcome"]=="applied":
            assert v["optimizer_applied"] and o["optimizer_step_calls"]==1 and o["adam_step_after"]==step and all(x==0 for _,x in o["amp_found_inf"])
            i+=1;owned+=n
            if coefficient: pairs+=len(window["pairs"])
            if step==164: zero_case=dict(step=step,first_window_owners=window["owned_targets"],whole_B4_owners=n,raw_aux=raw,logged_objective=v["objective"],recomputed_ordinary=base)
        else:
            assert o["outcome"]=="amp_skip" and not v["optimizer_applied"] and o["optimizer_step_calls"]==0 and o["adam_step_after"]==step-1
            assert o["rng_restored_after_skip"] and any(x>0 for _,x in o["amp_found_inf"]) and o["amp_after"]["scale"]==o["amp_before"]["scale"]*o["amp_before"]["backoff_factor"]
            skips+=1
    assert (i,owned,pairs)==(127,32779,504 if coefficient else 0) and max(total_errors)<1e-6
    assert complete["arm"]==name and complete["applied_suffix_steps"]==127 and complete["owned_suffix_targets"]==32779 and complete["cumulative_step"]==254 and complete["cumulative_owned_targets"]==65755 and complete["endpoint"]==endpoint
    assert complete["physical_suffix_attempts"]==len(journal)==127+skips and complete["verified_amp_skips"]==skips and complete["native_sparse_occurrences"]==pairs
    assert complete["relation_coefficient"]==coefficient and complete["physical_fit_target_presentations"]==sum(r["owned_targets"] for r in journal)
    assert len(ev)==28 and endpoint["arm"]==name and endpoint["step"]==254 and sum(e["owned_targets"] for e in ev)==118080
    for j,(a,e) in enumerate(zip(endpoint["articles"],ev,strict=True)):
        assert a==loader(f"{name}/dev-step-0254/article-{j:02d}.json") and e["logical_step"]==254 and e["doc_id"]==a["article_id"] and e["owned_targets"]==a["per_article"]["valid_tokens"]
    assert math.isclose(math.fsum(total_times),complete["synchronized_fit_wall_s_sum"],rel_tol=1e-12)
    peak={k:max(x[k] for x in peaks) for k in ("allocated","reserved")}
    assert complete["peak_gpu_memory_bytes"]==peak
    return {k:v for k,v in complete.items() if k!="endpoint"} | {
        "max_reconstructed_objective_abs_error":max(total_errors),"empty_support_step":zero_case,
        "mean_nll":endpoint["mean_nll"],"perplexity":endpoint["perplexity"],"valid_tokens":118080,"verified_sidecars":len(ev)}

def audit(archive,gate_ref,root):
    payload=blob(archive)
    prefix=archive.rsplit("/",1)[0]+"/"
    manifest=info(prefix+"NATIVE-FILES.json")
    desc=lambda r:{"sha256":sha(r),"bytes":len(r)}
    assert {"sha256":manifest["zip_sha256"],"bytes":manifest["zip_bytes"]}==desc(payload)
    assert manifest["member_count"]==len(manifest["members"]) and manifest["original_article_sidecars"]==56 and manifest["original_attempt_journals"]==2
    gate_raw=blob(gate_ref);gate=json.loads(gate_raw);subject=info(SOURCE)
    assert gate["source_sha256"]==subject["source_sha256"] and gate["independent_review"]["file_sha256"]==sha(blob(SOURCE))
    assert gate["status"]=="authorized" and gate["execution_id"]=="W2-WARM-R1-SUFFIX"
    bounds=gate["limits"]
    assert (bounds["max_utility_wall_s"],bounds["max_utility_updates"],bounds["max_arm_precharges"],bounds["max_arm_amp_skips"],bounds["max_arm_applied"],bounds["max_evaluation_targets"])==(300,262,131,4,127,236160)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names=z.namelist();assert len(set(names))==len(names) and set(names)==set(manifest["members"])
        for n in names: assert manifest["members"][n]==desc(z.read(n))
        def raw(path):
            matches=[n for n in names if n==path or n.endswith("/"+path)]
            assert len(matches)==1,(path,matches)
            return z.read(matches[0])
        load=lambda n:json.loads(raw(n));journal=lambda n:[json.loads(d) for d in raw(n).splitlines()]
        assert raw("gate.json")==gate_raw
        ghash=sha(gate_raw)
        identity=load("identity.json");prov=load("provenance.json");execution=load("execution-plan.json");status=load("latest-run-status.json")
        assert identity==prov["identity"] and identity["gate_sha256"]==status["gate_sha256"]==ghash and prov["source_sha256"]==subject["source_sha256"]
        assert identity["seed"]==209837 and identity["arms"]==ARMS and identity["development_ownership_sha256"]==gate["development_ownership_sha256"]
        assert identity["device"]["fingerprint_sha256"]==gate["owner"]["gpu"]["fingerprint_sha256"]
        assert execution["original_restore_separately_per_arm"] and execution["final_endpoint_step_and_targets_each"]==[254,118080]
        assert [(a["arm"],a["family"],a["slot"],a["beta"],a["temperature"],a["relation_coefficient"],a["scale"]) for a in execution["arms_in_order"]]==[(ARMS[0],"ordinary_kd",3,.5,2,0,1),(ARMS[1],"trig_r1",0,.5,2,4,1)]
        record=journal("budget.jsonl");outer=load("observer.json")
        assert record[0]["event"]=="launch" and record[-1]["event"]=="exit" and len({r["segment"] for r in record})==1 and {r["gate_sha256"] for r in record}=={ghash}
        assert record[-1]["status"]==status["status"]=="complete" and not record[-1]["exceeded_allocation"]
        assert outer["gate_sha256"]==ghash and outer["exit_code"]==0 and not outer["hard_timeout"] and outer["job_active_processes_at_exit"]==0
        elapsed=outer["elapsed_process_s"]
        assert abs(elapsed-(datetime.fromisoformat(outer["finished_utc"])-datetime.fromisoformat(outer["started_utc"])).total_seconds())<.1
        assert 0<record[-1]["total_charged_s"]<=elapsed<=300 and status["same_source_restores"]==2
        start=[load(a+"/restore.json") for a in ARMS];assert start[0]==start[1]
        old=info(PACK+"native/checkpoint-identity.json");s=dict(start[0]);digest0=s.pop("restore_sha256");assert digest(s)==digest0 and status["source_restore_sha256"]==digest0
        assert s["source_checkpoint_sha256"]==old["archive_sha256"] and s["student_tensor_sha256"]==old["student_tensor_sha256"] and s["source_step"]==127 and s["source_owned_targets"]==32976
        assert s["optimizer"]["slot_count"]==76 and s["amp_sha256"]==digest(old["historical_AMP_scaler"])
        assert s["cpu_rng_sha256"]==old["saved_RNG"]["cpu_rng"]["sha256"] and s["cuda_rng_sha256"]==old["saved_RNG"]["cuda_rng"]["sha256"]
        updates=[r for r in record if r["event"]=="update_attempt"];evals=[r for r in record if r["event"]=="evaluation_attempt"]
        assert [r["global_attempt"] for r in updates]==list(range(1,len(updates)+1)) and len(updates)<=262 and len(evals)==56
        assert [(r["arm"],r["event"]) for r in record if r["event"] in ("update_attempt","evaluation_attempt")]==[(arm,ev) for arm in ARMS for ev,items in [("update_attempt",updates),("evaluation_attempt",evals)] for r in items if r["arm"]==arm]
        expected,truth=tape(root)
        results={};endpoints={}
        for j,arm in enumerate(ARMS):
            name=arm+"/"
            end=load(name+"endpoint-0254.json");c=load(name+"complete.json")
            assert status["arms"][j]==c and c["source_restore_sha256"]==digest0
            endpoints[arm]=end
            results[arm]=check_arm(arm,journal(name+"fit-attempts.jsonl"),[r for r in updates if r["arm"]==arm],
                [r for r in evals if r["arm"]==arm],end,c,expected,truth,load)
        assert status["scientific_suffix_updates_total"]==254 and status["scientific_suffix_owned_tokens_total"]==65558 and status["actual_fit_attempts"]==len(updates)
        assert status["development_owned_targets_total"]==record[-1]["evaluation_target_reserve"]==236160 and status["prior_control_refits"]==status["calibration_anchors"]==0
        assert sum(results[a]["whole_arm_wall_s"] for a in ARMS)<elapsed and results[ARMS[0]]["student_tensor_sha256"]!=results[ARMS[1]]["student_tensor_sha256"]
        return {"native":archive,"sha256":sha(payload),"files_verified":len(names),"gate":gate_ref,"gate_sha256":ghash,"elapsed_whole_process_s":elapsed,
                "native_budget_s":record[-1]["total_charged_s"],"wave_after_s":elapsed+bounds["campaign_prior_gpu_s"],"pid":status["pid"],"remaining":0,
                "observed_paired_start":start[0],"arms":results,"contrasts":outcome(*(endpoints[a] for a in ARMS)),
                "resource_scope":"Per-arm wall, synchronized native training/evaluation and allocator baselines/peaks are recorded separately. Compact return contains owner-reported final checkpoint hashes.", "raw_score_precision":"float64 article sums; differences computed from the same original sidecars and true owner keys"}

if __name__=="__main__":
    archive,gate,root,output=sys.argv[1:]
    Path(output).write_bytes((json.dumps(audit(archive,gate,Path(root)),indent=2,allow_nan=False)+"\n").encode())
