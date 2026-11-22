"""Reconcile the sealed native GPU process with independently reconstructed scientific measurements."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

from device_receipts import FAMILY, blob, h

PROCESS="d2563353821ef8b0b0a3e69935b1a509c027fb54"
PEER="handoff/language-efficiency-v1/peer/"

def compile_report(raw, verified):
    process=json.loads(blob(PROCESS,PEER+"PROCESS.json"))
    ack=json.loads(blob(PROCESS,PEER+"ACK.json"))
    release=json.loads(blob(PROCESS,"handoff/language-efficiency-v1/RUNNABLE.json"))
    rec=json.loads(raw)
    assert h(raw)==verified["raw_sha256"] and verified["verified_steps"]==15
    assert process["native_pid"]==rec["pid"] and process["exit_code"]==rec["exit_code"]==0 and not process["hard_timeout"]
    assert process["runner_sha256"]==rec["runner_sha256"]==ack["runner_sha256"]
    assert ack["selected_device"]==rec["runtime"]["gpu"]["cuda_name"]
    assert release["source_commit"]=="e0f2957dc847d9b10eeb2c86073eb4d837e24383" and process["release_commit"]==ack["pinned_release"]
    assert math.isclose(process["native_invocation_wall_s"],rec["invocation_wall_s"],abs_tol=1e-7)
    elapsed=(datetime.fromisoformat(process["finished_utc"])-datetime.fromisoformat(process["launch_utc"])).total_seconds()
    assert abs(elapsed-process["observed_process_wall_s"])<.1
    assert 0 < rec["invocation_wall_s"] <= process["observed_process_wall_s"] < 60*ack["cooperative_minutes"] <= 60*ack["external_limit_minutes"]
    assert len(rec["optimizer_steps"]) <= ack["max_attempts_this_invocation"] <= release["allocation_step_cap"]
    mode_stats={}
    n=verified["owned_targets"]
    for mode in FAMILY:
        rows=[r for r in rec["optimizer_steps"] if r["mode"]==mode and not r["warmup"]]
        assert len(rows)==2
        wall=[r["wall_s"] for r in rows]
        event=[r["gpu_event_ms"] for r in rows]
        mode_stats[mode]={"owned_targets_per_step":n,"wall_s":wall,"event_ms":event,
            "owned_targets_per_wall_s":[n/v for v in wall],"pooled_owned_targets_per_wall_s":2*n/sum(wall),
            "mean_wall_ms":1000*statistics.mean(wall),"actual_position":[r["position"] for r in rows],
            "peak_allocated_bytes":[r["memory_peak_bytes"]["allocated"] for r in rows],
            "peak_reserved_bytes":[r["memory_peak_bytes"]["reserved"] for r in rows],
            "baseline_allocated_bytes":[r["memory_baseline_bytes"]["allocated"] for r in rows],
            "baseline_reserved_bytes":[r["memory_baseline_bytes"]["reserved"] for r in rows],
            "delta_allocated_bytes":[r["memory_peak_delta_bytes"]["allocated"] for r in rows],
            "delta_reserved_bytes":[r["memory_peak_delta_bytes"]["reserved"] for r in rows]}
    compact_micro=[{"panel":v["panel"],"dense":v["dense"],"candidate":v["candidate"],
        "wall_dense_ms":v["wall_ms"]["base_median"],"wall_candidate_ms":v["wall_ms"]["candidate_median"],
        "wall_ratio":v["wall_ms"]["median_log_ratio_exp"],"wall_interval":v["wall_ms"]["bootstrap_95"],
        "event_ratio":v["cuda_event_ms"]["median_log_ratio_exp"],"event_interval":v["cuda_event_ms"]["bootstrap_95"],
        "faster_wall_blocks":v["wall_ms"]["faster_blocks"],"blocks":v["wall_ms"]["blocks"]} for v in verified["micro"]]
    return {"execution":rec["execution_id"],"mode":rec["mode"],"device":ack["selected_device"],"native_pid":process["native_pid"],
            "native_runner_sha256":rec["runner_sha256"],"native_invocation_wall_s":rec["invocation_wall_s"],
            "observed_process_wall_s":process["observed_process_wall_s"],"observed_process_gpu_hours":process["observed_process_wall_s"]/3600,
            "warmups":5,"measured_steps":10,"steps_total":15,"micro":compact_micro,"whole_steps":mode_stats,
            "whole_step_pair_ratios":[{"dense":v["dense"],"candidate":v["candidate"],"wall_by_repeat":v["wall_ms"]["base_over_candidate"],
                "event_by_repeat":v["cuda_event_ms"]["base_over_candidate"]} for v in verified["macro"]],
            "in_step_relation_share":None,"share_reason":"No internal two-role Huber forward/backward clock in the measured native optimizer step. The standalone microclock measures a different, student-only signed-VJP workload.",
            "raw_result_sha256":h(raw),"native_cap_disposable_updates":ack["max_attempts_this_invocation"],"allocation_minutes":release["allocation_gpu_minutes"]}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    parser.add_argument("independent",type=Path)
    a=parser.parse_args()
    print(json.dumps(compile_report(a.result.read_bytes(),json.loads(a.independent.read_bytes())),indent=2))
