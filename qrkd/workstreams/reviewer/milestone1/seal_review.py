"""Verify announced immutable endpoints with the original pre-outcome scoring inspector."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from inspect_bundle import HERE, json_bytes, require, sha
from inspect_fallback import OWNER, read_job

FROZEN = "182310492decf08fe38eb31560dacfbcc0d5cc3e"


def review(directory, announced):
    for name in ("inspect_bundle.py", "inspect_fallback.py", "input_reference.json", "relation_schedule.json"):
        pinned = subprocess.check_output(["git","show",FROZEN+":workstreams/reviewer/milestone1/"+name])
        actual = (HERE/name).read_bytes()
        require(pinned.replace(bytes([13,10]),bytes([10])) == actual.replace(bytes([13,10]),bytes([10])), "reviewer scoring adapter changed")
    ref=json_bytes((HERE/"input_reference.json").read_bytes())
    owner=json_bytes(subprocess.check_output(["git","show",OWNER+":handoff/wiki4080/FIT-OWNER.json"]))
    require(directory.name == owner["execution_id"], "different exclusive output folder")
    roster = {f"trial__development__{arm['family']}__s{arm['slot']}__{seed}" for seed in owner["seeds"] for arm in owner["arms"]}
    rows = []
    for item in announced:
        job, expected = item.split("=")
        require(job in roster and re.fullmatch("[0-9a-f]{64}",expected), "unknown job or invalid seal digest")
        folder = directory/"trial"/job
        row = read_job(folder, ref, owner, ref["runner"])
        blob = (folder/"endpoint-seal.json").read_bytes()
        seal = json_bytes(blob)
        require(sha(blob)==expected and seal["status"]=="sealed" and seal["device"]==owner["device"], "wrong endpoint seal")
        require((seal["experiment_id"],seal["execution_id"],seal["job_id"]) == (owner["experiment_id"],owner["execution_id"],job), "different enrollment")
        require(seal["initialization_sha256"] == row["init"], "seal initialization mismatch")
        for file,field in (("receipt.json","receipt_sha256"),("setup.json","setup_sha256"),("progress.jsonl","progress_sha256"),("student.latest.pt","checkpoint_sha256")):
            require(seal["files"][file] == row[field], "seal payload mismatch")
        rows.append({**row,"endpoint_seal_sha256":expected,"sealed_at":seal["sealed_at"]})
    indexed = {(r["seed"],r["method"]):r for r in rows}
    require(len(indexed)==len(rows), "duplicate endpoint")
    pairs=[]
    for seed in owner["seeds"]:
        if (seed,"ordinary_kd") in indexed and (seed,"trig_r1") in indexed:
            kd, trig = indexed[seed,"ordinary_kd"], indexed[seed,"trig_r1"]
            require(all(kd[key] == trig[key] for key in ("init","teacher","train_tape","train_targets","updates","applied_updates","gpu","dev_ownership","dev_targets")), "unequal paired conditions")
            pairs.append({"seed":seed,"trig_minus_kd_nll":trig["NLL"]-kd["NLL"],"trig_minus_kd_ppl":trig["PPL"]-kd["PPL"],"trig_over_kd_active_wall_ratio":trig["active_wall_s"]/kd["active_wall_s"]})
    return {"reviewer":"01a20188-c71a-7c51-9938-ddccdca93cd0","producer":"01a20188-8adf-7962-964e-10b5ba767bea",
            "independent_frozen_inspector":FROZEN,"owner_ref":OWNER,"launcher":"ab334522e5d45afd4f32d80e20bd5417b69edc32",
            "endpoint_count":len(rows),"complete_pair_count":len(pairs),"experiment":owner["experiment_id"],"execution":owner["execution_id"],
            "historical_external_rtx4080_fits":0,"rows":rows,"paired_descriptive_effects":pairs}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("cell",nargs="+",help="Frozen job identifier and announced endpoint seal SHA-256 joined by =")
    args=parser.parse_args()
    print(json.dumps(review(args.directory,args.cell),indent=2))
