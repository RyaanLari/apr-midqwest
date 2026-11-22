"""Verify the four GTX fallback fit receipts from their raw, sealed records."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path

from four_w2 import (
    BASE_PIN, DEV_OWNERS, EXPERIMENT, FALLBACK, FALLBACK_DEVICE, TRANSFER, TRAIN_TAPES,
    read, sha,
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def closely(actual, expected, allowance):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=allowance)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def check_trial(path, spec, manifest):
    directory=path/"trial"/spec["job_id"]
    receipt=read(directory/"receipt.json")
    seal=read(directory/"endpoint-seal.json")
    setup=read(directory/"setup.json")["identity"]
    schedule=manifest["paired_schedules"][str(spec["seed"])]
    need(set(seal["files"]) in ({"receipt.json","setup.json","progress.jsonl","student.latest.pt"},
                               {"receipt.json","setup.json","progress.jsonl","student.latest.pt",
                                "administrative-pauses.jsonl"}), "Unexpected endpoint seal file set.")
    for name,expected in seal["files"].items():
        need(sha(directory/name)==expected,f"Sealed file differs: {spec['job_id']} {name}")
    need(seal["job_id"]==receipt["job_id"]==setup["job_id"]==spec["job_id"],"Trial IDs differ.")
    need(seal["execution_id"]==setup["execution_id"]==FALLBACK,"Execution identity differs.")
    fit_keys=("phase","group","family","slot","seed","temperature","beta","relation_coefficient","scale")
    need(receipt["trial"]==setup["trial"]=={k:spec[k] for k in fit_keys},"Native slot differs.")
    need(seal["device"]==receipt["runtime"]["gpu"]==setup["gpu"]==FALLBACK_DEVICE,"GPU identity differs.")
    need(receipt["runtime"]["source_commit"]==BASE_PIN and receipt["runtime"]["deterministic_algorithms"],
         "Native runtime source or determinism differs.")
    need(receipt["checkpoint_sha256"]==seal["files"]["student.latest.pt"],"Archive SHA differs.")
    need(receipt["status"]=="complete" and receipt["steps"]==receipt["applied_updates"]==127,
         "Fixed-dose completion differs.")
    expected_sha,expected_dose=TRAIN_TAPES[spec["seed"]]
    need(receipt["schedule_sha256"]==setup["schedule_sha256"]==schedule["schedule_sha256"]==expected_sha,
         "Train schedule digest differs.")
    need(receipt["owned_train_tokens"]==schedule["owned_tokens"]==expected_dose,"Training tokens differ.")
    progress=jsonl(directory/"progress.jsonl")
    need(len(progress)==len(schedule["scheduled_windows"])==127,"Log does not cover the exact tape.")
    train_tokens=0
    relation_steps=0
    objective_error=0
    for step,(entry,windows) in enumerate(zip(progress,schedule["scheduled_windows"]),1):
        result=entry["result"]
        owned=sum(w["end"]-w["first_owned"] for w in windows)
        train_tokens+=owned
        need(entry["step"]==entry["applied_updates"]==step and result["optimizer_applied"] and
             result["valid_targets"]==owned and entry["owned_tokens_so_far"]==train_tokens,
             f"Progress dose or AMP application differs at step {step}.")
        observed=result["relation"]
        relation=0.0
        if spec["family"]=="trig_r1":
            w=windows[0]
            keys=observed["keys"]
            sample=f"{w['epoch']}/{w['document_id']}/{w['start']}-{w['end']}"
            count=w["end"]-w["first_owned"]
            length=w["end"]-w["start"]
            lower,upper=w["first_owned"]-1,w["end"]-2
            probes=[w["start"]+1,w["start"]+length//3,w["start"]+2*length//3,upper]
            if count<4:
                offsets=list(range(lower,upper+1))
            elif probes[0]>=lower and len(set(probes))==4:
                offsets=probes
            else:
                offsets=[lower+j*(count-1)//3 for j in range(4)]
            need([k["offset"] for k in keys]==offsets and
                 all(k["document_id"]==w["document_id"] and k["sample_id"]==sample for k in keys),
                 "The live relation uses the wrong first-row causal predictor identity.")
            expected=[[i,j] for i,j in ((0,1),(1,2),(0,1),(2,3)) if j<len(keys)]
            need(observed["pairs"]==expected,"Relation pair order or multiplicity differs.")
            if expected:
                relation=observed["raw_losses"]["relation"]
                need(math.isfinite(relation) and relation>=0,"Relation loss is invalid.")
                relation_steps+=1
        else:
            need(observed is None,"An ordinary KD row includes a relation.")
        value=(0.5*result["task_ce_sum"]+0.5*result["kd_sum"])/owned
        value+=spec["relation_coefficient"]*relation
        objective_error=max(objective_error,abs(value-result["objective"]))
    need(train_tokens==expected_dose and objective_error<=5e-6,"Training dose or reduction differs.")
    need(spec["family"]!="trig_r1" or relation_steps>0,"The trig R1 fit never exercised the relation.")
    dev=receipt["development"]
    expected_docs={row["document_id"]:row["tokens"]-1 for row in manifest["development"]["rows"]}
    docs={row["id"]:row["owned_targets"] for row in dev["documents"]}
    need(docs==expected_docs and len(dev["documents"])==len(docs)==32,"Development document owners differ.")
    need(dev["owned_key_sha256"]==DEV_OWNERS and dev["valid_tokens"]==sum(docs.values())==129276,
         "Development denominator differs.")
    total=math.fsum(row["nll_sum"] for row in dev["documents"])
    need(closely(dev["total_nll"],total,2e-9) and closely(dev["mean_nll"],total/129276,2e-14) and
         closely(dev["perplexity"],math.exp(total/129276),1e-10),"Development reduction differs.")
    return {
        "job_id":spec["job_id"],"family":spec["family"],"slot":spec["slot"],"seed":spec["seed"],
        "status":"complete","applied_updates":127,"owned_train_tokens":expected_dose,
        "owned_dev_tokens":129276,"dev_total_nll":dev["total_nll"],"dev_mean_nll":dev["mean_nll"],
        "dev_perplexity":dev["perplexity"],"fit_with_dev_wall_s":receipt["active_wall_s"],
        "fit_with_dev_cpu_s":receipt["active_cpu_s"],
        "update_wall_s_from_native_step_log":progress[-1]["active_wall_s"],
        "relation_exercised_updates":relation_steps,"max_objective_reduction_error":objective_error,
        "initialization_sha256":setup["initialization_sha256"],"train_tape_sha256":expected_sha,
        "dev_owners_sha256":DEV_OWNERS,"teacher_tensor_sha256":setup["teacher_tensor_sha256"],
        "final_model_tensor_sha256":receipt["final_model_tensor_sha256"],
        "sealed_checkpoint_sha256":receipt["checkpoint_sha256"],
        "endpoint_seal_sha256":sha(directory/"endpoint-seal.json"),
        "native_receipt_sha256":seal["files"]["receipt.json"],
        "amp_last_scale":progress[-1]["result"]["scale_after"],
    }


def audit(path,require_terminal):
    queue=read(path/"registered-queue.json")
    raw=read(path/"study-manifest.json")
    summary=read(path/"trial-summary.json")
    launches=jsonl(path/"launches.jsonl")
    expected=[(arm,slot,seed) for seed in (104729,104759) for arm,slot in (("ordinary_kd",3),("trig_r1",0))]
    need(queue["execution_id"]==FALLBACK and queue["ownership_transfer_commit"]==TRANSFER and
         [(r["family"],r["slot"],r["seed"]) for r in queue["rows"]]==expected,
         "The physical run used a different execution or assignment.")
    need(len(launches)==1 and launches[0]["new_calibration_updates"]==0,"Unexpected launch/calibration dose.")
    need(not raw["protected"] and raw["train"]["lane"]=="train" and raw["development"]["lane"]=="dev",
         "Posted development lanes differ.")
    known={row["job_id"] for row in queue["rows"]}
    actual={dr.name for dr in (path/"trial").iterdir() if dr.is_dir()}
    need(actual<=known,"An unregistered fit directory exists.")
    found=[s for s in queue["rows"] if (path/"trial"/s["job_id"]/"endpoint-seal.json").is_file()]
    rows=[check_trial(path,s,raw) for s in found]
    paired=[]
    for seed in (104729,104759):
        pair=[r for r in rows if r["seed"]==seed]
        if len(pair)<2:
            continue
        kd,trig=pair
        need(all(kd[k]==trig[k] for k in ("initialization_sha256","train_tape_sha256","teacher_tensor_sha256",
                                         "dev_owners_sha256","owned_train_tokens","owned_dev_tokens")),
             "Paired fit inputs differ.")
        paired.append({"seed":seed,"trig_minus_kd_dev_mean_nll":trig["dev_mean_nll"]-kd["dev_mean_nll"],
                       "trig_minus_kd_dev_perplexity":trig["dev_perplexity"]-kd["dev_perplexity"]})
    terminal=None
    if require_terminal:
        end=jsonl(path/"segment-exits.jsonl")
        process=read(path/"actual-process-exit.json")
        need(len(end)==1 and end[0]["status"]=="complete" and end[0]["completed"]==len(rows)==4
             and process["exit_code"]==end[0]["exit_code"]==0 and actual==known,"Four-fit process did not exit complete.")
        terminal={**end[0],"os_exit_verified":True,"actual_process_exit_utc":process["observed_exit_utc"]}
    return {"experiment_id":EXPERIMENT,"execution_id":FALLBACK,"disposition":"development score only",
            "hardware":launches[0]["device"],"launcher_commit":launches[0]["launcher_commit"],
            "native_commit":BASE_PIN,"queue_sha256":queue["queue_sha256"],"plan_file_sha256":sha(path/"registered-queue.json"),
            "shared_preparations":summary["common_prep_shared_charge_count"],
            "shared_cold_wall_s":summary["common_wall_s_each_group"],
            "calibration_reused_sha256":queue["calibration_receipt_sha256"],"rows":rows,"paired":paired,"terminal":terminal,
            "protocol_limit":"Two paired development seeds on one GTX device."}


def native_timing(path,report):
    """Pair direct UTC event stamps with the native monotonic fit durations."""
    rows=report["rows"]
    lines=(path/"runner.stdout.log").read_text(encoding="utf-8-sig").splitlines()
    events=[json.loads(line) for line in lines if line.startswith("{")]
    need([e["event"] for e in events]==["launch"]+["fit_start","fit_stop"]*4+["segment_exit"],
         "Missing or extra process-emitted events in the closed stdout log.")
    launched=datetime.fromisoformat(events[0]["start_utc"])
    previous=launched
    for row,start,stop in zip(rows,events[1:-1:2],events[2:-1:2]):
        ident=row["job_id"]
        need(start["job_id"]==stop["job_id"]==ident and stop["status"]=="complete" and stop["steps"]==127 and
             stop["wall_s"]==row["fit_with_dev_wall_s"],"Direct fit events differ from the native endpoint.")
        seal=read(path/"trial"/ident/"endpoint-seal.json")
        begin,done,sealed=(datetime.fromisoformat(value) for value in
                           (start["at"],stop["at"],seal["sealed_at"]))
        need(previous<=begin<=sealed<=done,"Native endpoint event stamps are out of chronological order.")
        row.update(fit_start_utc=start["at"],fit_stop_utc=stop["at"],seal_utc=seal["sealed_at"],
                   start_to_seal_wall_s=(sealed-begin).total_seconds(),
                   launch_to_seal_wall_s=(sealed-launched).total_seconds(),
                   bracket_wall_s=(done-begin).total_seconds())
        previous=done
    need(events[-1]["end_utc"]==report["terminal"]["end_utc"] and
         events[-1]["invocation_all_in_wall_s"]==report["terminal"]["invocation_all_in_wall_s"],
         "The emitted and persisted terminal timings differ.")
    report["timing_events_sha256_of_stdout"]=sha(path/"runner.stdout.log")
    return events


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--require-terminal",action="store_true")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--csv",type=Path)
    parser.add_argument("--events",type=Path)
    args=parser.parse_args()
    if args.events and not args.require_terminal:
        parser.error("Direct fit event export requires the process to close.")
    report=audit(args.root,args.require_terminal)
    if args.require_terminal:
        events=native_timing(args.root,report)
    if args.events:
        with args.events.open("x",encoding="utf8") as stream:
            for item in events:
                stream.write(json.dumps(item,allow_nan=False)+"\n")
    body=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf8") as stream:
            stream.write(body)
    else:
        print(body,end="")
    if args.csv:
        keys=["job_id","family","slot","seed","status","applied_updates","owned_train_tokens","owned_dev_tokens",
              "dev_total_nll","dev_mean_nll","dev_perplexity","fit_with_dev_wall_s","sealed_checkpoint_sha256",
              "fit_start_utc","seal_utc","start_to_seal_wall_s","launch_to_seal_wall_s"]
        with args.csv.open("x",encoding="utf8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=keys,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(report["rows"])


if __name__=="__main__":
    main()
