"""Audit an original native gradient-match archive. Never executes or scores a model."""
import argparse
from datetime import datetime
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
import zipfile

from analysis import analyze
from calibration_reader import check_cpu, check_device, git
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"language_coverage"))
from audit import fit_reference,digest
ORIG="30b0ccb88bf11847a1c96c285fcd9e4027ff289f:handoff/language-minilm-v1/peer/native-analysis.zip"
INIT="d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc"
REVIEW="9132de1ceeae0126bd8c6ff72ab2de98d189e596:workstreams/reviewer/language_strength_match/PRELAUNCH_REVIEW.json"


def audit(spec,gate_ref,root):
    binary=git(spec)
    cpu=check_cpu(Path(__file__).resolve().with_name("cpu_results.json"))
    signed=git(REVIEW)
    with zipfile.ZipFile(io.BytesIO(git(ORIG))) as original:
        original_cal=json.loads(original.read("W2-MINILM1/calibration.json"))
    with zipfile.ZipFile(io.BytesIO(binary)) as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        prefix=spec.rsplit("/",1)[0]+"/"
        delivery=json.loads(git(prefix+"NATIVE-ANALYSIS.json"))
        descriptor=lambda b:{"bytes":len(b),"sha256":sha256(b).hexdigest()}
        assert delivery["archive"]==descriptor(binary) and set(delivery["members"])==set(names)
        for n in names:
            assert descriptor(z.read(n))==delivery["members"][n]
        for n in ("calibration-anchors.jsonl","calibration.json","budget.jsonl","latest-run-status.json"):
            assert z.read("W2-GMATCH-R1/"+n)==git(prefix+n)
        def get(file):
            matches=[k for k in names if k==file or k.endswith("/"+file)]
            assert len(matches)==1,(file,matches)
            return z.read(matches[0])
        def load(file):
            return json.loads(get(file))
        def journal(file):
            return list(map(json.loads,get(file).splitlines()))
        gate_raw=git(gate_ref);gate=json.loads(gate_raw);gh=sha256(gate_raw).hexdigest()
        assert get("gate.json")==gate_raw and gate["source_sha256"]==json.loads(signed)["source_sha256"]
        assert gate["independent_review"]["file_sha256"]==sha256(signed).hexdigest()
        assert gate["limits"]["max_utility_updates"]==131 and gate["limits"]["max_amp_skips"]==4
        assert gate["limits"]["max_applied_updates"]==127 and gate["limits"]["max_calibration_anchors"]==4
        assert gate["limits"]["max_utility_wall_s"]==900
        cal=load("calibration.json");hist=journal("calibration-anchors.jsonl")
        assert hist==cal["anchors"] and cal["training_anchor_tape"]==[a["window_digest"] for a in hist]
        assert cal["signed_gate_sha256"]==gh and cal["source_sha256"]==gate["source_sha256"]["calibration.py"]
        assert cal["initialization_sha256"]==INIT and cal["teacher_tensor_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
        c=check_device(cpu,cal)
        prior=[]
        for a,m in zip(hist,original_cal["anchors"],strict=True):
            assert a["window_digest"]==m["batch_input_sha256"]
            prior.append({"anchor":a["anchor_index"],"new_device_sparse_unweighted":a["sparse_l2"],
                     "original_minilm_cal_device_four_times_R1":m["weighted_r1_grad_l2"],
                     "new_four_sparse_over_original":4*a["sparse_l2"]/m["weighted_r1_grad_l2"]})
        assert c["admitted"]==cal["eligible_for_fit"] and cal["four_anchor_fit_target_presentations"]==1087
        log=journal("budget.jsonl");last=log[-1];status=load("latest-run-status.json")
        ob=load("observer.json")
        assert len({a["segment"] for a in log})==1 and log[0]["event"]=="launch" and last["event"]=="exit"
        assert all(l["gate_sha256"]==gh for l in log) and status["gate_sha256"]==gh
        assert not last["exceeded_allocation"] and last["status"]==status["status"]
        assert ob["gate_sha256"]==gh and ob["exit_code"]==0 and not ob["hard_timeout"] and ob["job_active_processes_at_exit"]==0
        outer=ob["elapsed_process_s"]
        stamp=(datetime.fromisoformat(ob["finished_utc"])-datetime.fromisoformat(ob["started_utc"])).total_seconds()
        assert abs(outer-stamp)<.1 and 0<cal["elapsed_synchronized_wall_s"]<last["total_charged_s"]<=outer<=900
        updates=[r for r in log if r["event"]=="update_attempt"]
        evals=[r for r in log if r["event"]=="evaluation_attempt"]
        report={"archive_ref":spec,"archive_sha256":sha256(binary).hexdigest(),"archive_members":len(names),
                "gate_ref":gate_ref,"gate_sha256":gh,"native_status":status["status"],"device_calibration":c,
                "crosscheck_existing_sparse_parameter_norms":prior,"physical_calibration":{
                  "fit_anchor_B4s":len(hist),"fit_windows":sum(len(a["rows"]) for a in hist),
                  "owned_fit_target_presentations":sum(a["owned_targets"] for a in hist),
                  "ordered_covered_occurrences":sum(a["edge_occurrences"] for a in hist),
                  "ordered_sparse_occurrences":sum(a["rows"][0]["count"] for a in hist),
                  "optimizer_applications":0,"synchronized_calibration_s":cal["elapsed_synchronized_wall_s"]},
                "physical_fit_attempts":len(updates),"charged_evaluation_targets":sum(r["owned_targets"] for r in evals),
                "native_budget_s":last["total_charged_s"],"outer_gpu_process_wall_s":outer,
                "cumulative_remote_gpu_s":gate["limits"]["campaign_prior_gpu_s"]+outer,
                "process_pid":status["pid"],"remaining_processes":ob["job_active_processes_at_exit"]}
        report["verified_archive_files"]=len(delivery["members"])
        report["sum_sparse_squared_l2"]=math.fsum(a["sparse_sq"] for a in hist)
        report["sum_covered_squared_l2"]=math.fsum(a["covered_sq"] for a in hist)
        report["native_ratio_weighted_sparse_over_covered"]=cal["joint_scaled_norm_ratio"]
        report["per_anchor_matched_sparse_over_covered"]=cal["matched_sparse_to_covered_norm_at_each_anchor"]
        assert delivery["native_pid"]==status["pid"]==log[0]["pid"] and len(hist)==delivery["physical_anchor_count"]
        assert delivery["coefficient_unrounded"]==cal["lambda_sparse"] and delivery["outer_wall_s"]==outer
        assert delivery["status"]==status["status"] and delivery["updated_wave_gpu_s"]==report["cumulative_remote_gpu_s"]
        if not c["admitted"]:
            assert status["status"]=="ineligible" and status["calibration_anchors"]==4
            assert status["scientific_fit_updates"]==status["physical_fit_attempts"]==status["scored_targets"]==0
            assert status["calibration_optimizer_updates"]==status["historical_control_refits"]==0
            assert len(updates)==len(evals)==last["attempted_updates"]==last["evaluation_target_reserve"]==0
            assert not any("endpoint-" in n or "fit-attempts" in n or "/dev-step-" in n for n in names)
            report["decision"]="valid target-device calibration outside registered range; zero fits and zero new article scores"
            return report
        assert status["status"]=="complete" and status["calibration_optimizer_updates"]==0 and status["historical_control_refits"]==0
        arm="strength_matched_sparse_r1"; complete=load(arm+"/complete.json");endpoint=load(arm+"/endpoint-0127.json")
        assert complete==status["fit"] and complete["endpoint"]==endpoint and len(evals)==28
        assert complete["owned_training_targets"]==32976 and complete["applied_updates"]==127
        tries=journal(arm+"/fit-attempts.jsonl")
        assert len(tries)==len(updates) and sum(r["owned_targets"] for r in evals)==118080
        groups,_=fit_reference(root)
        i=skips=owned=pairs=0
        errors=[]
        for charge,row in zip(updates,tries,strict=True):
            assert i<127 and skips<4 and i+skips<131
            v=row["values"];o=row["observation"];rel=v["relation"]
            assert charge["logical_step"]==row["logical_step"]==i+1 and charge["global_attempt"]==row["charged_attempt"]==i+skips+1
            expected=groups[i];den=sum(w["owned_targets"] for w in expected)
            assert row["owned_targets"]==v["valid_targets"]==charge["expected_owned_targets"]==den
            assert rel["pairs"]==expected[0]["pairs"] and rel["keys"]==expected[0]["keys"]
            errors.append(abs(v["objective"]-(.5*v["task_ce_sum"]+.5*v["kd_sum"])/den - c["joint_sparse_lambda"]*rel["raw_losses"]["relation"]))
            if o["outcome"]=="applied":
                assert v["optimizer_applied"] and o["optimizer_step_calls"]==1 and o["adam_step_before"]==i and o["adam_step_after"]==i+1
                assert all(q==0 for _,q in o["amp_found_inf"])
                i+=1;owned+=den;pairs+=len(rel["pairs"])
            else:
                assert o["outcome"]=="amp_skip" and not v["optimizer_applied"] and o["optimizer_step_calls"]==0
                assert o["adam_step_before"]==o["adam_step_after"]==i and o["rng_restored_after_skip"]
                assert any(q>0 for _,q in o["amp_found_inf"]) and o["amp_after"]["scale"]==o["amp_before"]["scale"]*o["amp_before"]["backoff_factor"]
                skips+=1
        assert (i,owned,pairs)==(127,32976,507) and max(errors)<1e-6 and skips<4
        for j,(a,e) in enumerate(zip(endpoint["articles"],evals,strict=True)):
            assert load(f"{arm}/dev-step-0127/article-{j:02}.json")==a
            assert e["doc_id"]==a["article_id"] and e["owned_targets"]==a["per_article"]["valid_tokens"]
        report.update(scientific_updates=i, scientific_fit_targets=owned, sparse_occurrences=pairs,physical_skips=skips,
                      max_signed_objective_error=max(errors),article_decisions=analyze(endpoint))
        return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("zip_ref");p.add_argument("gate_ref");p.add_argument("canonical_root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_bytes((json.dumps(audit(a.zip_ref,a.gate_ref,a.canonical_root),indent=2,allow_nan=False)+"\n").encode())
