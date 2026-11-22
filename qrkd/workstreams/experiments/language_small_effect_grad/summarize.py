"""Verify the native read-only panel and reduce its fit-only numerical receipts."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from statistics import median
from zipfile import ZipFile

from run import ANCHORS, CHECKPOINTS, DEVICE, ID, NATIVE, OWNED, SEEDS, SOURCE, STATES, TAPE, WALL, need

FULL = "all_unique_parameters"
DELTA = "fp32_rounded_counterfactual_adamw_displacement_grams"
PIN = {"run.py":"42f56af83a84485ab8d5993c0476a4ebeb240a261c8c35eac9b1dac11cb89429",
       "probe.py":"4addbe51bc34f4334d2867ea98cfe0d5ffa7e311f685d3c26c19d95ce145d3dc"}
PAIRS = [[0,1],[1,2],[0,1],[2,3]]
STATE_POSITIONS = [(seed,state) for seed in SEEDS for state in STATES]
ROSTER = [(seed,state,step,owned) for seed,state in STATE_POSITIONS
          for step,owned in zip(ANCHORS,OWNED,strict=True)]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def content(archive):
    with ZipFile(archive) as pack:
        members={}
        for entry in pack.infolist():
            if entry.is_dir():
                continue
            path=PurePosixPath(entry.filename)
            need(not path.is_absolute() and ".." not in path.parts,"Invalid native archive path.")
            name=path.name
            if name in ("gate.json","identity.json","terminal.json","meter.jsonl") or (
                name.startswith(("state-","probe-","summary-")) and name.endswith(".json")):
                need(name not in members,"Duplicate native receipt basename.")
                members[name]=pack.read(entry)
    return members


def finite(x):
    return type(x) in (float,int) and math.isfinite(x)


def stats(values):
    have=[x for x in values if x is not None]
    need(all(finite(x) for x in have),"A defined receipt quantity is nonfinite.")
    return {"defined":len(have),"median":median(have) if have else None,
            "min":min(have) if have else None,"max":max(have) if have else None}


def check_grams(group,parameters):
    modules={name.rsplit(".",1)[0] for name in parameters}
    expect=modules | {f"transformer.h.{n}" for n in range(6)} | {FULL}
    need(set(group)==expect and group[FULL]["parameters"]==30339456,
         "A parent block, native named module or full unique parameter count is missing.")
    need(sum(group[name]["parameters"] for name in modules)==group[FULL]["parameters"],
         "Module record counts do not partition the unique student coordinates.")
    for key in ("ordinary_l2","combined_l2","weighted_relation_l2","combined_minus_ordinary_l2",
                "direct_minus_composed_l2"):
        if key in group[FULL]:
            total=math.fsum(group[name][key]**2 for name in modules)
            need(math.isclose(total,group[FULL][key]**2,rel_tol=1e-12,abs_tol=1e-20),
                 "Float64 module norms do not reproduce the global norm.")
    for layer,row in group.items():
        for key,val in row.items():
            if val is not None:
                need(finite(val) and (abs(val)<=1 if key.endswith("cosine") else val>=0),
                     "Invalid Gram statistic.")
        a=row["ordinary_l2"]
        relative=row["combined_relative_change"]
        need((relative is None if a==0 else math.isclose(relative,row["combined_minus_ordinary_l2"]/a)),
             "Relative combined change differs from its norm and denominator.")
        if "nonzero_relation_coords" in row:
            total=row["nonzero_relation_coords"]
            need(0<=row["combined_equals_ordinary_on_relation_coords"]<=total<=row["parameters"]
                 and 0<=row["f32_composed_equals_ordinary_on_relation_coords"]<=total,
                 "Cancellation telemetry exceeds the live coordinate census.")


def inspect_probe(record,durable,label):
    seed,state,step,owned=label
    need((record["seed"],record["state"],record["step_one_based"],record["applied_updates"])==
         (seed,state,step,0),"Expected exactly one gradient-only cell at fixed seed/state/step.")
    witness=record["witness"]
    trial=record["ordinary_trial"]
    need((witness["step"],witness["owned_targets"],witness["pair_occurrences"])==(step,owned,4)
         and (trial["temperature"],trial["beta"],trial["relation_coefficient"])==(2,.5,0)
         and record["paired_rng_before"]==durable["rng_sha256"],
         "Native paired objective, owner count or restored RNG differs.")
    kd,comb=record["native_ordinary"],record["native_combined"]
    need(kd["relation"] is None and comb["relation"]["pairs"]==PAIRS
         and kd["valid_targets"]==comb["valid_targets"]==owned
         and all(kd[name]==comb[name] for name in ("kd_sum","task_ce_sum")),
         "The common task/KD objective or original ordered relation changed.")
    rel=comb["relation"]
    keys={k:rel[k] for k in ("keys","pairs","triples")}
    need(digest(json.dumps(keys,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())==
         witness["relation_sha256"],"Native relation receipt differs from exact held tape.")
    for route in ("ordinary_amp","combined_amp"):
        meta=record[route]
        found=meta["found_inf_per_device"]
        need(meta["actual_optimizer_step_calls"]==0 and meta["native_scale_before"]==durable["amp"]
             and meta["scaled"]["tensors_with_grad"]==meta["unscaled"]["tensors_with_grad"]==76
             and found and meta["would_apply"]==(not any(found.values()))
             and meta["unscaled"]["finite"]==meta["scaled"]["finite"]==meta["would_apply"],
             "Native AMP metadata cannot establish read-only paired live-parameter scope.")
        if not meta["would_apply"]:
            before=meta["native_scale_before"]
            need(meta["disposable_scale_after"]["scale"]==before["scale"]*before["backoff_factor"],
                 "Expected disposable native scale backoff was not observed.")
    aux=record["isolated_weighted_relation_amp_finite"]
    params=durable["named_parameter_names"]
    disconnected=aux["disconnected_parameters"]
    need(set(disconnected)<=set(params) and len(set(disconnected))==len(disconnected)
         and aux["tensors_with_grad"]+len(disconnected)==76,
         "Missing auxiliary coordinates are not separately identified.")
    grads=record["gradient_grams"]
    need((grads is not None)==(record["ordinary_amp"]["would_apply"] and record["combined_amp"]["would_apply"]),
         "Nonfinite primary gradient route was used in a finite Gram.")
    if grads:
        check_grams(grads,params)
        need(("weighted_relation_l2" in grads[FULL])==aux["finite"],"Nonfinite auxiliary used in a finite Gram.")
    check_grams(record[DELTA],params)
    for amp,key in (("ordinary_amp","ordinary_l2"),("combined_amp","combined_l2")):
        if not record[amp]["would_apply"]:
            need(record[DELTA][FULL][key]==0,"A skipped disposable branch produced a nonzero displacement.")
    need(0<=record["peak_allocated_bytes"]<=record["peak_reserved_bytes"]
         and finite(record["curve_seconds"]) and record["curve_seconds"]>0,"Invalid fit-only performance meter.")


def collect(data,outer):
    gate=json.loads(data["gate.json"])
    identity=json.loads(data["identity.json"])
    terminal=json.loads(data["terminal.json"])
    sha=digest(data["gate.json"])
    need(identity["execution_id"]==terminal["execution_id"]==gate["execution_id"]==ID
         and identity["gate_sha256"]==terminal["gate_sha256"]==sha
         and terminal["source_sha256"]==identity["source_sha256"]==gate["source_sha256"]==PIN
         and gate["status"]=="authorized" and gate["hard_outer_s"]==WALL
         and gate["original_checkpoint_sha256"]==CHECKPOINTS
         and gate["native_commit"]==NATIVE and gate["registration_sha256"]==SOURCE["registration"]
         and gate["fit_tape_sha256"]==identity["fit_tape_sha256"]==TAPE
         and identity["inputs"]["development_data_payload_opened"] is False,
         "Original fit-only recipe, gate or native source differs.")
    duration=outer["elapsed_process_s"]
    need(outer["packet"]==ID and outer["gate_sha256"]==sha and outer["wall_cap_s"]==WALL
         and outer["supervisor_sha256"]==gate["supervisor_sha256"]
         and outer["active_at_exit"]==outer["job_active_processes_at_exit"]==0
         and outer["exit_code"]==0 and outer["hard_timeout"] is False
         and outer["native_pid"]==terminal["pid"] and outer["native_pid"]!=outer["launcher_pid"]
         and outer["monitor_error"] is False and outer["matched_argv"] is True and outer["synthetic"] is False
         and outer["state"]=="closed_parent_verification_pending"
         and 0<terminal["duration_native_s"]<=duration<=WALL,
         "Completed inner panel does not bind a real, cleanly closed bounded process.")
    need(terminal["status"]=="complete" and terminal["error"] is None
         and (terminal["paired_probes"],terminal["physical_fit_target_presentations_precharged"],
              terminal["paired_owner_presentations"],terminal["ordered_auxiliary_occurrences_precharged"])==
             (24,13044,6522,96)
         and all(terminal[name]==0 for name in ("applied_updates","development_evaluations","development_scores_read")),
         "Real terminal did not close the complete prescribed fit-only panel.")
    device=identity["runtime"]["device"]
    need(device["fingerprint_sha256"]==DEVICE and device["name"]=="NVIDIA GeForce RTX 4070 Laptop GPU",
         "Native diagnostic device differs from the actual signed adapter.")
    ledger=list(map(json.loads,data["meter.jsonl"].splitlines()))
    need(len(ledger)==50 and ledger[0]["event"]=="measure_begin" and ledger[-1]["event"]=="terminal"
         and ledger[0]["pid"]==terminal["pid"] and ledger[-1]["status"]=="complete"
         and ledger[-1]["paired_probes"]==24,"Incomplete native paired precharge/close ledger.")
    states={}
    measurements=[]
    for index,(seed,state,step,owned) in enumerate(ROSTER,1):
        sid=f"{seed}-{state}"
        name=f"probe-{sid}-{step:03}.json"
        record=json.loads(data[name])
        if sid not in states:
            held=json.loads(data[f"state-{sid}.json"])
            need((held["completed_adam_updates"],held["counterfactual_adam_step"],held["checkpoint_sha256"])==
                 ((0,1,None) if state=="cold" else (127,128,CHECKPOINTS[f"seed-{seed}/{state}"]))
                 and held["unique_tensors"]==len(set(held["named_parameter_names"]))==76
                 and held["unique_parameters"]==30339456 and held["no_gradient_clipping"] is True,
                 "Original checkpoint, optimizer cursor or unique parameter census differs.")
            g=held["param_group"]
            need((g["lr"],g["weight_decay"],g["betas"],g["eps"])==(.00005,.01,[.9,.999],1e-8),
                 "Recovered native AdamW group configuration changed.")
            states[sid]=held
        inspect_probe(record,states[sid],(seed,state,step,owned))
        pre,post=ledger[2*index-1:2*index+1]
        need((pre["event"],pre["index"],pre["seed"],pre["state"],pre["step_one_based"],pre["owned_targets_per_route"],
              pre["physical_full_batch_presentations"],pre["applied_updates"])==
                  ("paired_backprop_precharge",index,seed,state,step,owned,2,0)
             and (post["event"],post["index"],post["sha256"],post["applied_updates"])==
                  ("paired_backprop_complete",index,digest(data[name]),0),"A paired meter row or original cell seal differs.")
        measurements.append(record)
    out={"execution_id":ID,"device":device,"native_source":PIN,"gate_sha256":sha,"fit_tape_sha256":TAPE,
         "original_checkpoint_sha256":CHECKPOINTS,"native_pid":terminal["pid"],
         "launcher_pid":outer["launcher_pid"],"controller_pid":outer["controller_pid"],
         "controller_affinity":outer["controller_affinity_before_process_creation"],
         "started_utc":outer["started_utc"],"finished_utc":outer["finished_utc"],
         "job_outer_s":duration,"native_s":terminal["duration_native_s"],
         "summed_synchronized_cell_s":math.fsum(v["curve_seconds"] for v in measurements),
         "highest_allocated_bytes":max(v["peak_allocated_bytes"] for v in measurements),
         "highest_reserved_bytes":max(v["peak_reserved_bytes"] for v in measurements),
         "paired_cells":len(measurements),"paired_owner_presentations":6522,"physical_presentations":13044,
         "ordered_auxiliary_occurrences":96,"actual_optimizer_updates":0,"development_evaluations":0,
         "would_skip_ordinary":sum(not v["ordinary_amp"]["would_apply"] for v in measurements),
         "would_skip_combined":sum(not v["combined_amp"]["would_apply"] for v in measurements),
         "nonfinite_isolated_terms":sum(not v["isolated_weighted_relation_amp_finite"]["finite"] for v in measurements),
         "disconnected_auxiliary_tensors":sorted({n for v in measurements for n in
                                                  v["isolated_weighted_relation_amp_finite"]["disconnected_parameters"]}),
         "groups":[]}
    for seed,state in STATE_POSITIONS:
        rows=[v for v in measurements if (v["seed"],v["state"])==(seed,state)]
        whole=[(v["gradient_grams"] or {}).get(FULL,{}) for v in rows]
        step=[v[DELTA][FULL] for v in rows]
        summary=json.loads(data[f"summary-{seed}-{state}.json"])
        need((summary["seed"],summary["state"],summary["anchors"])==(seed,state,list(ANCHORS)),
             "A native fit-only state summary changed.")
        timings={k:stats([x.get(k) for x in whole]) for k in
                 ("ordinary_l2","weighted_relation_l2","weighted_relation_to_ordinary","ordinary_relation_cosine",
                  "combined_relative_change","direct_minus_composed_l2")}
        recorded=summary["full_parameter_four_anchor_statistics"]
        for k,value in timings.items():
            orig=recorded["gradient_grams/"+k]
            r=None if not value["defined"] else [value["min"],value["max"]]
            need((orig["defined_anchors"],orig["median"],orig["range"])==(value["defined"],value["median"],r),
                 "Computed metric does not reproduce the sealed four-anchor summary.")
        delta={k:stats([x.get(k) for x in step]) for k in
               ("ordinary_l2","combined_minus_ordinary_l2","combined_relative_change","ordinary_combined_cosine")}
        fractions=[x["combined_equals_ordinary_on_relation_coords"]/x["nonzero_relation_coords"]
                   if x.get("nonzero_relation_coords") else None for x in whole]
        rounded=[x["f32_composed_equals_ordinary_on_relation_coords"]/x["nonzero_relation_coords"]
                 if x.get("nonzero_relation_coords") else None for x in whole]
        blocks={}
        for layer in ("transformer.wte","transformer.wpe",*(f"transformer.h.{n}" for n in range(6)),"transformer.ln_f"):
            blocks[layer]=stats([(v["gradient_grams"] or {}).get(layer,{}).get("weighted_relation_to_ordinary")
                                 for v in rows])
        out["groups"].append({"seed":seed,"state":state,"gradient_metrics":timings,"counterfactual_displacement":delta,
                              "direct_unchanged_nonzero_auxiliary_fraction":stats(fractions),
                              "f32_composed_unchanged_nonzero_auxiliary_fraction":stats(rounded),
                              "per_block_weighted_gradient_ratios":blocks})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--observer",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    out=collect(content(a.archive),json.loads(a.observer.read_bytes()))
    out["archive_sha256"]=digest(a.archive.read_bytes())
    out["outer_observer_sha256"]=digest(a.observer.read_bytes())
    with a.output.open("x",encoding="utf8",newline="\n") as file:
        json.dump(out,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__=="__main__":
    main()
