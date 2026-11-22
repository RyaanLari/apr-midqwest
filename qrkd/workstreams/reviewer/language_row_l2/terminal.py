"""Verify the returned original custody archive, gradient admission, update journal and article totals."""
from datetime import datetime
from decimal import Decimal, localcontext
import io
import json
import math
from pathlib import Path
import sys
import zipfile

from field_check import PREVIOUS, SOURCE, blob, numerical, sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_strength_match"))
from analysis import analyze
from audit import CUSTODY, BASE_PATH, UTILITY, fit_reference, totals

CPU="ed3f785e9ad5ab795bdd9183be250712f0c3a3f0:workstreams/reviewer/language_row_l2/CPU_FIELD_REVIEW.json"
ARM="row_l2_sparse_r1"
OLD_GPU="a40d2012b9058275772f4fb4d66dfba921d568ae:handoff/language-pair-coverage-v1/peer/gmatch/calibration.json"

def check_updates(updates,tries,root):
    groups,_=fit_reference(root)
    i=skips=owned=pairs=0
    deviations=[]
    for charge,row in zip(updates,tries,strict=True):
        assert i<127 and skips<4 and i+skips<131
        expected=groups[i]
        den=sum(w["owned_targets"] for w in expected)
        v,o=row["values"],row["observation"]
        rel=v["relation"]
        assert charge["arm"]==ARM and charge["global_attempt"]==row["charged_attempt"]==i+skips+1
        assert charge["logical_step"]==row["logical_step"]==i+1 and charge["expected_owned_targets"]==row["owned_targets"]==v["valid_targets"]==den
        assert rel["pairs"]==expected[0]["pairs"] and rel["keys"]==expected[0]["keys"]
        deviations.append(abs(v["objective"]-(.5*v["task_ce_sum"]+.5*v["kd_sum"])/den-.025*rel["raw_losses"]["relation"]))
        assert o["amp_found_inf"] and 0<o["synchronized_native_step_s"]
        if o["outcome"]=="applied":
            assert v["optimizer_applied"] and o["optimizer_step_calls"]==1 and o["adam_step_before"]==i and o["adam_step_after"]==i+1
            assert all(n==0 for _,n in o["amp_found_inf"])
            i+=1;owned+=den;pairs+=len(rel["pairs"])
        else:
            assert o["outcome"]=="amp_skip" and not v["optimizer_applied"] and o["optimizer_step_calls"]==0
            assert o["adam_step_before"]==o["adam_step_after"]==i and o["rng_restored_after_skip"]
            assert any(n>0 for _,n in o["amp_found_inf"]) and o["amp_after"]["scale"]==o["amp_before"]["scale"]*o["amp_before"]["backoff_factor"]
            skips+=1
    assert (i,owned,pairs)==(127,32976,507) and max(deviations)<1e-6
    return (skips, max(deviations))

def compare(endpoint):
    data=analyze(endpoint)["comparisons"]
    kd=json.loads(blob(f"{UTILITY}:{BASE_PATH}/ordinary_kd/endpoint-0127.json"))
    roster=json.loads(blob(CUSTODY))
    a,b=totals(endpoint,roster),totals(kd,roster)
    with localcontext() as c:
        c.prec=100
        deltas=[Decimal.from_float(a[k])-Decimal.from_float(b[k]) for k in a]
        d=sum(deltas)
        decisive=d<=-Decimal(".02")*118080 and all(d-x<0 for x in deltas)
    return {"comparisons":data,"primary":"ordinary_kd","mechanism":"registered_trig_r1","all_28_gate":decisive}

def run(archive,gate_ref,root):
    payload=blob(archive)
    prefix=archive.rsplit("/",1)[0]+"/"
    delivery=json.loads(blob(prefix+"NATIVE-ANALYSIS.json"))
    inventory=delivery["members"]
    def desc(raw): return {"sha256":sha(raw),"bytes":len(raw)}
    assert desc(payload)==delivery["archive"]
    gate_bytes=blob(gate_ref);gate=json.loads(gate_bytes);gh=sha(gate_bytes)
    proof=json.loads(blob(SOURCE));cpu=json.loads(blob(CPU))
    assert gate["source_sha256"]==proof["source_sha256"] and gate["independent_review"]["file_sha256"]==sha(blob(SOURCE))
    assert gate["cpu_eligibility"]["calibration_sha256"]==cpu["calibration_sha256"] and gate["cpu_eligibility"]["input_sha256"]==cpu["input_sha256"]
    assert gate["cpu_eligibility"]["independent_review_ref"] and gate["conditional_fit_authorized"] and gate["protected_lanes"] is False
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names=z.namelist()
        assert len(set(names))==len(names) and set(names)==set(inventory)
        for n in names: assert desc(z.read(n))==inventory[n]
        def member(f):
            paths=[k for k in names if k==f or k.endswith("/"+f)]
            assert len(paths)==1,(f,paths)
            return z.read(paths[0])
        def load(f): return json.loads(member(f))
        def log(f): return list(map(json.loads,member(f).splitlines()))
        assert gate_bytes==member("gate.json")
        cal=load("calibration.json")
        assert cal["anchors"]==log("calibration-anchors.jsonl") and cal["gate_sha256"]==gh
        assert cal["device"]=="cuda:0" and cal["teacher_dtype"]=="torch.float16" and cal["isolated_numerical_scale"]==65536
        assert cal["teacher_tensor_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
        assert cal["physical_fit_only_target_presentations"]==1087
        rows,median=numerical(cal,json.loads(blob(PREVIOUS)),False)
        old=json.loads(blob(OLD_GPU))
        for x,a,b in zip(rows,cal["anchors"],old["anchors"],strict=True):
            assert a["roster_sha256"]==b["window_digest"]
            x["relative_to_prior_cuda_ordinary_norm"]=a["ordinary_l2"]/b["ordinary_l2"]
            x["relative_to_prior_cuda_weighted_native_norm"]=a["native_weighted_l2"]/(.025*b["sparse_l2"])
        provenance=load("provenance.json")
        hw=provenance["actual_device"]
        assert hw["name"]==gate["owner"]["gpu"]["name"] and hw["fingerprint_sha256"]==gate["owner"]["gpu"]["fingerprint_sha256"]
        budget=log("budget.jsonl");status=load("latest-run-status.json");outer=load("observer.json")
        launch,end=budget[0],budget[-1]
        assert launch["event"]=="launch" and end["event"]=="exit" and {r["gate_sha256"] for r in budget}=={gh}
        assert len({r["segment"] for r in budget})==1 and end["status"]==status["status"] and not end["exceeded_allocation"]
        assert outer["exit_code"]==0 and not outer["hard_timeout"] and outer["job_active_processes_at_exit"]==0 and outer["gate_sha256"]==gh
        outer_wall=outer["elapsed_process_s"]
        assert abs(outer_wall-(datetime.fromisoformat(outer["finished_utc"])-datetime.fromisoformat(outer["started_utc"])).total_seconds())<.1
        assert 0<cal["wall_s_synchronized"]<end["total_charged_s"]<=outer_wall<=gate["limits"]["max_utility_wall_s"]<=900
        up=[r for r in budget if r["event"]=="update_attempt"]
        ev=[r for r in budget if r["event"]=="evaluation_attempt"]
        out={"archive":archive,"archive_sha256":sha(payload),"raw_file_count":len(names),"gate_ref":gate_ref,"gate_sha256":gh,
             "device":hw,"native_pid":status["pid"],"status":status["status"],"four_anchor_ratios":[x["row_over_base"] for x in rows],
             "median_ratio":median,"device_anchors":rows,"cpu_median":cpu["median_ratio"],"calibration_extra_fit_only_targets":1087,
             "synchronized_calibration_seconds":cal["wall_s_synchronized"],"native_budget_seconds":end["total_charged_s"],
             "whole_process_seconds":outer_wall,"cumulative_wave_gpu_seconds":gate["limits"]["campaign_prior_gpu_s"]+outer_wall,
             "remaining_native_processes":outer["job_active_processes_at_exit"],"physical_fit_attempts":len(up),"evaluation_attempts":len(ev)}
        if not .01<=median<=.1:
            assert status["status"]=="ineligible" and status["applied_updates"]==status["development_targets"]==len(up)==len(ev)==0
            assert not any("endpoint-" in n or "fit-attempts" in n or "/dev-step-" in n for n in names)
            out["decision"]="accepted_native_calibration_without_fit"
            return out
        identity=load("identity.json")
        assert identity["coefficient"]==.025 and identity["cpu_median_ratio"]==cpu["median_ratio"] and identity["gpu_median_ratio"]==median
        assert identity["gpu_calibration_sha256"]==sha(member("calibration.json")) and identity["cpu_calibration_sha256"]==cpu["calibration_sha256"]
        assert status["status"]=="complete" and status["historical_control_refits"]==0 and status["coefficient"]==.025
        complete=load(ARM+"/complete.json");endpoint=load(ARM+"/endpoint-0127.json");tries=log(ARM+"/fit-attempts.jsonl")
        assert status["fit"]==complete and complete["endpoint"]==endpoint and len(ev)==28
        assert sum(r["owned_targets"] for r in ev)==end["evaluation_target_reserve"]==118080
        skips,error=check_updates(up,tries,root)
        assert end["attempted_updates"]==len(up)==127+skips and complete["amp_skipped_attempts"]==skips
        assert complete["owned_training_targets"]==32976 and complete["applied_updates"]==127
        for j,(a,r) in enumerate(zip(endpoint["articles"],ev,strict=True)):
            assert a==load(f"{ARM}/dev-step-0127/article-{j:02}.json") and r["doc_id"]==a["article_id"] and r["owned_targets"]==a["per_article"]["valid_tokens"]
        timings=[r["observation"]["synchronized_native_step_s"] for r in tries]
        memory={k:max(r["observation"]["gpu_memory_bytes"][k] for r in tries) for k in ("peak_allocated","peak_reserved")}
        assert complete["max_gpu_bytes"]==memory and math.isclose(math.fsum(timings),complete["synchronized_native_step_wall_s_sum"],rel_tol=1e-12)
        out.update(applied=127,verified_amp_skips=skips,scientific_fit_targets=32976,scientific_sparse_occurrences=507,
                   physical_fit_target_presentations=sum(r["owned_targets"] for r in tries),validation_owners=118080,
                   journal_objective_max_abs_error=error,peak_during_native_steps_bytes=memory,synchronized_steps_wall_s=math.fsum(timings),
                   endpoint_model_sha256=complete["student_tensor_sha256"],native_checkpoint_reported_sha256=complete["checkpoint_sha256"],
                   mean_nll=endpoint["mean_nll"],ppl=endpoint["perplexity"],article_evidence=compare(endpoint),
                   decision="accepted_scoped_one_seed_public_development_endpoint")
        return out

if __name__=="__main__":
    archive,gate,root,output=sys.argv[1:]
    Path(output).write_bytes((json.dumps(run(archive,gate,Path(root)),indent=2,allow_nan=False)+"\n").encode())
