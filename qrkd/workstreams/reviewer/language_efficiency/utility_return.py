"""Validate the sealed external return and all budget charges, then apply the frozen article estimator."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

from utility_reader import ARMS,GATE,PLAN,blob,check_receipt,digest

PREFIX = "handoff/language-utility-v1/peer/"


def inspect(ref):
    def read(path):
        return subprocess.check_output(["git","show",f"{ref}:{PREFIX}{path}"])
    def data(path):
        return json.loads(read(path))
    def journal(path):
        return [json.loads(line) for line in read(path).splitlines()]
    manifest=data("COMPLETE.json")["payload"]
    for name, entry in manifest.items():
        body=read(name)
        assert len(body)==entry["bytes"] and sha256(body).hexdigest()==entry["sha256"]
    main=data("RETURN.json")
    status=data("evidence/latest-run-status.json")
    results=check_receipt(status)
    plan=json.loads(blob(PLAN))
    gate=json.loads(blob(GATE))
    identity=data("evidence/identity.json")
    assert identity["device"]["fingerprint_sha256"]==gate["owner"]["gpu"]["fingerprint_sha256"]
    assert identity["model_teacher_sha256"]==gate["expected_teacher_fp16_tensor_sha256"]
    assert identity["native_commit"]==gate["native_commit"] and identity["compiled_plan_sha256"]==digest(plan)
    assert main["process_tree_exit_code"]==0 and main["processes_in_job_at_exit"]==0 and main["registered_pids_absent_from_postexit_device_inventory"]
    assert main["owner"]==gate["owner"]["native_thread_id"] and main["native_pid"]==data("PROCESS.json")["native_pid"]
    logs=journal("evidence/budget.jsonl")
    assert logs[0]["event"]=="launch" and logs[-1]["event"]=="exit" and logs[-1]["status"]=="complete"
    assert all(x["gate_sha256"]==status["gate_sha256"] and x["segment"]==logs[0]["segment"] for x in logs)
    assert {x["event"] for x in logs}=={"launch","exit","evaluation_attempt","update_attempt"}
    charges=[r for r in logs if r["event"]=="update_attempt"]
    assert [x["global_attempt"] for x in charges]==list(range(1,382))
    index=data("evidence/raw-sha256.json")
    arm_stats={}
    historic=[]
    for arm in plan["arm_order"]:
        complete=data(f"trials/{arm}/complete.json")
        end=data(f"trials/{arm}/endpoint-0127.json")
        seal=data(f"trials/{arm}/SEAL.json")
        for filename in ("complete.json","endpoint-0127.json"):
            physical=read(f"trials/{arm}/{filename}")
            assert sha256(physical).hexdigest()==seal["native_receipts_sha256"][filename]
        assert complete==next(a for a in status["arms"] if a["arm"]==arm) and complete["endpoints"]==[end]
        assert seal["method"]==plan["arms"][arm] and seal["run_identity_sha256"]==digest(identity)
        assert seal["window_tape_sha256"]==plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"]
        assert index[f"W2-LU1-R1/{arm}/student.latest.pt"]["sha256"]==complete["checkpoint_sha256"]
        rows=journal(f"evidence/{arm}-applied-updates.jsonl")
        paired=[r for r in charges if r["arm"]==arm]
        scored=[r for r in logs if r["event"]=="evaluation_attempt" and r["arm"]==arm]
        assert len(rows)==len(paired)==127 and len(scored)==28
        cumulative=0
        for i,(row,attempt) in enumerate(zip(rows,paired),1):
            cumulative+=row["owned_targets"]
            assert row["step"]==attempt["logical_step"]==i and row["owned_so_far"]==cumulative
            assert row["optimizer_applied"] is True and row["owned_targets"]==attempt["expected_owned_targets"]
            assert row["charged_global_attempt"]==attempt["global_attempt"] and row["wall_s"]>0
        owners=[r["owned_targets"] for r in rows]
        if historic:
            assert owners==historic
        historic=owners
        for r,article in zip(scored,end["articles"],strict=True):
            assert r["logical_step"]==127 and r["doc_id"]==article["article_id"] and r["owned_targets"]==article["per_article"]["valid_tokens"]
        arm_stats[arm]={"train_owners":cumulative,"applied_and_charged":len(paired),"unique_scored_articles":len(scored),
                       "evaluation_owners":sum(r["owned_targets"] for r in scored),"train_step_wall_s":math.fsum(r["wall_s"] for r in rows),
                       "evaluation_wall_s":math.fsum(r["elapsed_wall_s"] for r in end["articles"]),
                       "nll":end["mean_nll"],"ppl":end["perplexity"],
                       "original_step_journal_sha256":index[f"W2-LU1-R1/{arm}/optimizer-steps.jsonl"]["sha256"]}
        assert cumulative==32976
    assert sum(v["evaluation_owners"] for v in arm_stats.values())==354240
    assert main["outer_process_wall_s"]>=logs[-1]["elapsed_seconds"]
    assert main["outer_process_wall_s"]<=gate["limits"]["max_utility_wall_s"]
    clock={k:main[k] for k in ("outer_process_wall_s","native_invocation_wall_s","prior_actual_remote_gpu_process_s","remote_wave_actual_gpu_process_s_through_utility")}
    assert abs(clock["prior_actual_remote_gpu_process_s"]+clock["outer_process_wall_s"]-clock["remote_wave_actual_gpu_process_s_through_utility"])<1e-9
    return {"return_ref":ref,"verified_sealed_payloads":len(manifest),"native_status_sha256":manifest["evidence/latest-run-status.json"]["sha256"],
            "device":identity,"charges":arm_stats,"time":clock,"article_statistics":results}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_bytes((json.dumps(inspect(a.ref),indent=2,allow_nan=False)+"\n").encode())
