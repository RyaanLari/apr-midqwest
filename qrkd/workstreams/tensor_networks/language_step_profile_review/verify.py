"""Read immutable Git evidence only. No model, payload, accelerator or benchmark imports."""
import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from math import isclose, fsum
from pathlib import Path
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[3]
RETURN = "1ee1a9385fd3daf1813c3b700f453eaff6be00d9"
PIN = "294e909b7c8c4b33296294f90d560fdc9708d196"
PRIOR = "29976288efd759ce41a4da60123a2b53f6d04ef7"
PACK = "handoff/language-efficiency-v1/"
PEER = PACK + "profile/peer/"
MODES = ("ordinary_kd", "dense_r1", "trig_r1")
HASHES = {}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def blob(commit, path):
    b = git("show", commit + ":" + path)
    HASHES[commit + ":" + path] = sha256(b).hexdigest()
    return b


def peer(name):
    return blob(RETURN, PEER + name)


def close(a, b):
    assert isclose(a, b, abs_tol=1e-11, rel_tol=1e-12), (a, b)


def lo_med_hi(values):
    return [min(values), median(values), max(values)]


def verify():
    result = json.loads(peer("result.json"))
    journal = [json.loads(line) for line in peer("events.jsonl").splitlines()]
    env = json.loads(peer("environment.json"))
    ret = json.loads(peer("RETURN.json"))
    pin_bytes = peer("PIN.json")
    pin = json.loads(pin_bytes)
    proc = json.loads(peer("PROCESS.json"))
    ack = json.loads(peer("ACK.json"))
    assert ret["source_pin_commit"] == ""
    actual_pin = git("log", "--first-parent", "-1", "--diff-filter=A", "--format=%H",
                     RETURN, "--", PEER + "PIN.json").decode().strip()
    assert actual_pin == PIN == proc["pin_commit"]
    lineage = git("rev-list", "--first-parent", "--ancestry-path", PIN + ".." + RETURN).decode().splitlines()
    assert len(lineage) == 3 and lineage[0] == RETURN
    assert git("rev-parse", lineage[-1] + "^").decode().strip() == PIN
    assert pin_bytes == blob(PIN, PEER + "PIN.json")
    assert sha256(pin_bytes).hexdigest() == ret["source_pin_sha256"]
    for name, digest in pin["sha256"].items():
        assert peer(name) == blob(PIN, PEER + name)
        assert digest == HASHES[RETURN + ":" + PEER + name]
    assert sha256(blob(pin["protocol_commit"], PACK + "profile/PROTOCOL.md")).hexdigest() == ack["protocol_sha256"]
    assert sha256(blob(PIN, PACK + "runner/benchmark.py")).hexdigest() == result["prior_runner_sha256"]
    assert result["source_sha256"] == pin["sha256"]["profile_step.py"]
    native_source = blob(pin["native_commit"], "src/qrkd/comparative_language_train.py").decode()
    assert "scaler.step(optimizer)" in native_source and "scaler.update()" in native_source
    for name, expected in ret["native_files"].items():
        raw = peer(name)
        assert len(raw) == expected["bytes"] and sha256(raw).hexdigest() == expected["sha256"]
    supervisor = ret["execution_supervisor"]
    supervisor_bytes = (json.dumps(supervisor, indent=2) + "\n").encode()
    assert ret["supervisor_receipt"] == {"bytes": len(supervisor_bytes), "sha256": sha256(supervisor_bytes).hexdigest()}
    assert supervisor["runner_sha256"] == proc["runner_sha256"] == result["source_sha256"]
    assert supervisor["supervisor_sha256"] == proc["supervisor_sha256"] == pin["sha256"]["supervise.py"]
    assert supervisor["argv_sha256"] == proc["argv_sha256"] and supervisor["command"] == proc["argv"]
    assert proc["argv"][-2:] == ["--wall-seconds", "325"]
    assert proc["launcher_pid"] == supervisor["launcher_pid"] == 38752
    assert proc["native_pid"] == result["pid"] == 13252
    assert supervisor["exit_code"] == result["exit_code"] == 0 and not supervisor["hard_timeout"]
    assert supervisor["hard_cap_s"] == 360 and supervisor["job_active_processes_at_exit"] == 0
    assert 0 < result["invocation_wall_s"] <= supervisor["elapsed_process_s"] <= 360
    assert supervisor["prior_packet_attempts"] == 0 and supervisor["termination_requested_at_s"] == 348
    dt = datetime.fromisoformat
    host_elapsed = (dt(supervisor["finished_utc"]) - dt(supervisor["started_utc"])).total_seconds()
    assert abs(host_elapsed - supervisor["elapsed_process_s"]) < .01
    assert all(j["pid"] == result["pid"] for j in journal)
    assert all(dt(a["utc"]) <= dt(b["utc"]) for a,b in zip(journal,journal[1:]))
    assert journal[0]["event"] == "run_start" and journal[1]["event"] == "device_ready"
    assert env == result["environment"] and env["gpu_model"] == ack["cuda_device"] == journal[1]["gpu_model"]
    assert env["driver_version"] == journal[1]["driver_version"] and proc["first_device_evidence"]["utc"] == journal[1]["utc"]
    assert dt(supervisor["started_utc"]) <= dt(journal[0]["utc"]) < dt(journal[-1]["utc"]) <= dt(supervisor["finished_utc"])
    assert journal[-1]["result_sha256"] == ret["native_files"]["result.json"]["sha256"] and journal[-1]["event"] == "run_stop"
    rows = result["steps"]
    assert len(rows) == result["attempted_updates"] == result["applied_updates"] == pin["attempts_planned"] == 15
    assert result["packet_attempt_cap"] == pin["cumulative_packet_step_limit"] == 20
    assert result["full_fits"] == result["development_scores"] == result["physical_shots"] == 0
    phases = [(j, n, MODES[shift:]+MODES[:shift]) for j,n,shift in
              [("native",-1,0),("warmup",0,0),("measured",1,0),("measured",2,1),("measured",3,2)]]
    schedule = [(phase,n,i,m) for phase,n,order in phases for i,m in enumerate(order)]
    assert [(r["phase"],r["round"],r["position"],r["mode"]) for r in rows] == schedule
    assert len(journal) == 3 + len(rows)*3
    controls = result["controls"]
    previous = json.loads(blob(PRIOR, PACK+"peer/result.json"))
    for k in ("seed","tape_sha256","owned_targets","scheduled_windows","teacher_tensor_sha256","teacher_dtype",
              "student_dtype","fit_payload_sha256","initialization_sha256","adamw","dropout_seed"):
        assert controls[k] == previous["batch"][k]
    assert controls["logical_and_micro_rows"] == [4,1] and controls["owned_targets"] == 319
    assert controls["native_base"] == pin["native_commit"] and controls["input_commit"] == pin["input_commit"]
    assert result["status"] == "complete" and previous["status"] == "complete"
    metrics = {}
    measured = defaultdict(dict)
    native_clocks = {}
    for i,r in enumerate(rows):
        num,mode,phase = i+1,r["mode"],r["phase"]
        start, trans, stop = journal[2+i*3:5+i*3]
        assert [x["event"] for x in (start,trans,stop)] == ["step_start","optimizer_transition","step_done"]
        assert num == r["attempt"] and all(j["attempt"] == num for j in (start,trans,stop))
        assert start["mode"] == stop["mode"] == mode and start["phase"] == phase
        assert trans["applied"] and stop["applied"] and r["checks_passed"]
        obj = r["objectives"]
        assert obj["optimizer_applied"] and obj["valid_targets"] == 319
        assert obj["scale_before"] == obj["scale_after"] == trans["scale_before"] == trans["scale_after"] == 65536
        assert r["mask"] == rows[0]["mask"] and r["mask"]["ordered_target_keys_sha256"] == controls["owned_target_keys_sha256"]
        assert r["mask"]["owned_per_row"] == [127,64,64,64]
        for window, checks in zip(controls["scheduled_windows"], r["mask"]["ids_attention_mask_sha256_by_row"], strict=True):
            start_offset, end = window["start"], window["end"]
            attention = bytes([1]) * (end - start_offset)
            scored = bytes(int(j >= window["first_owned"]) for j in range(start_offset + 1,end))
            assert checks[1:] == [sha256(attention).hexdigest(), sha256(scored).hexdigest()]
        assert r["trial"]["temperature"] == 2 and r["trial"]["beta"] == .5
        if mode == MODES[0]:
            assert obj["relation"] is None and r["route"] == [] and r["trial"]["relation_coefficient"] == 0
        else:
            rel = obj["relation"]
            assert rel["pairs"] == [[0,1],[1,2],[0,1],[2,3]]
            assert [k["offset"] for k in rel["keys"]] == [1,42,85,126]
            assert [route["role"] for route in r["route"]] == ["student","teacher"]
            assert all(route["actual_backend"] == mode and route["shape"] == [4,32] and route["pairs"] == 4 for route in r["route"])
            assert r["trial"]["relation_coefficient"] == .025 and r["trial"]["scale"] == 1
        raw = obj["relation"]["raw_losses"]["relation"] if obj["relation"] else 0.
        reconstructed = (obj["task_ce_sum"]+obj["kd_sum"])/(2*319) + r["trial"]["relation_coefficient"]*raw
        error = abs(reconstructed-obj["objective"])
        assert error <= 2e-5
        metrics.setdefault(mode, {})["objective_reconstruction_error"] = error
        split = phase != "native" and mode != MODES[0]
        assert r["implementation"] == ("split" if split else "native")
        if phase == "native":
            native_clocks[mode] = r["whole_step"]["wall_s"]*1000
        else:
            ctrl = next(v for v in rows[:3] if v["mode"] == mode)
            c = r["comparison_to_native"]
            assert ctrl["objectives"] == obj and ctrl["trial"] == r["trial"] and ctrl["route"] == r["route"]
            assert all(v == 0 for v in c["component_abs_errors"].values()) and c["max_abs_tolerance"] == 2e-5
            for field in ("parameter_update","unscaled_parameter_gradient"):
                v = c[field]
                assert v["tensors_compared"] == v["trainable_tensors"] == 76
                assert v["split_l2"] == v["reference_l2"] > 0
                assert v["max_abs_error"] == v["difference_l2"] == v["relative_l2_error"] == 0
                metrics.setdefault(mode, {})[field+"_l2"] = v["split_l2"]
        if split:
            tap = r["tap"]
            assert tap["injections"] == 1 and tap["scaled_vjp_l2"] > 0 and tap["tap_dtype"] == "torch.float32"
            close(tap["incoming_cotangent"], 1638.4000244140625)
            metrics[mode]["scaled_tap_vjp_l2"] = tap["scaled_vjp_l2"]
        else:
            assert r["tap"] is None and r["relation_forward"] is None and r["relation_student_vjp"] is None
        close(stop["wall_s"],r["whole_step"]["wall_s"])
        if phase != "measured":
            continue
        item={}
        for clock,field,fac,numfield,fracfield in [("host","wall_s",1000,"relation_wall_s","fraction"),
                                                 ("stream","stream_ms",1,"relation_stream_ms","stream_fraction")]:
            fwd=r["relation_forward"][field] if split else 0.
            vjp=r["relation_student_vjp"][field] if split else 0.
            whole=r["whole_step"][field]
            part=fsum([fwd,vjp])
            assert 0 <= part < whole
            close(part,r[numfield]);close(part/whole,r[fracfield])
            if clock == "host":
                close(stop["relation_wall_s"],part)
                other = ret["measured_rounds"][r["round"]-1]["by_mode"][mode]
                close(whole, other["whole_step_s"]);close(part,other["relation_s"]);close(part/whole,other["fraction"])
            item[clock]={"forward_ms":fwd*fac,"student_vjp_ms":vjp*fac,"relation_ms":part*fac,
                         "whole_ms":whole*fac,"fraction_pct":100*part/whole}
        measured[r["round"]][mode]=item
    paired={}
    summary={}
    for mode in MODES:
        summary[mode]={}
        for clock in ("host","stream"):
            xs=[m[mode][clock] for m in measured.values()]
            summary[mode][clock]={field:lo_med_hi([x[field] for x in xs]) for field in xs[0]}
            summary[mode][clock]["ratio_of_sums_pct"]=100*fsum(x["relation_ms"] for x in xs)/fsum(x["whole_ms"] for x in xs)
            summary[mode][clock]["total_relation_ms"]=fsum(x["relation_ms"] for x in xs)
            summary[mode][clock]["total_whole_ms"]=fsum(x["whole_ms"] for x in xs)
    for rnd,d in measured.items():
        a,b,k=[d[m]["host"] for m in ("trig_r1","dense_r1","ordinary_kd")]
        diffs={"trig_minus_dense_fraction":(a["fraction_pct"]-b["fraction_pct"])/100,
               "trig_minus_dense_relation_wall_s":(a["relation_ms"]-b["relation_ms"])/1000,
               "trig_minus_dense_whole_wall_s":(a["whole_ms"]-b["whole_ms"])/1000,
               "dense_minus_kd_whole_wall_s":(b["whole_ms"]-k["whole_ms"])/1000,
               "trig_minus_kd_whole_wall_s":(a["whole_ms"]-k["whole_ms"])/1000}
        for tag,v in diffs.items():
            close(v,result["paired"][rnd-1][tag]);close(v,ret["measured_rounds"][rnd-1]["paired_differences"][tag])
            paired.setdefault(tag,[]).append(v)
    for tag,values in paired.items():
        close(ret["median_paired_differences"][tag],median(values))
    old={m:lo_med_hi([s["wall_s"]*1000 for s in previous["optimizer_steps"] if not s["warmup"] and s["mode"] == m]) for m in MODES}
    return {"source_pin_recovered":actual_pin,"return_first_parent_chain_to_pin":lineage+[PIN],"digests":HASHES,
            "owner":ack["named_roles"][0],"environment":env,"launcher_pid":proc["launcher_pid"],"native_pid":proc["native_pid"],
            "supervisor_wall_s":supervisor["elapsed_process_s"],"native_wall_s":result["invocation_wall_s"],
            "matched_tape":controls["tape_sha256"],"ordered_targets":controls["owned_target_keys_sha256"],
            "attempts_by_phase":{"native":3,"warmup":3,"measured":9},"metrics":metrics,
            "native_reference_once_ms":native_clocks,"measured":measured,"min_median_max_and_pooled_fractions":summary,
            "paired_host_by_round":paired,"previous_full_call_min_median_max_ms":old,
            "gate":"Reported comparison covers 76/76 trainable tensors per check; individual tensors and Adam buffers were not returned."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(verify(),indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_bytes(data.encode())
    else:
        print(data,end="")
