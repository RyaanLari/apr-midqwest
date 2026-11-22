"""Read and independently aggregate the four exclusive GTX jobs without running returned code."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from inspect_bundle import HERE, json_bytes, require, sha, summary, verify_native

OWNER = "136f14fc143549c96b63ed0e7942581c57a29d0f"
DEVICE = "NVIDIA GeForce GTX 1650 with Max-Q Design"
EDGES = [[0,1],[1,2],[0,1],[2,3]]


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_progress(receipt, progress, plan):
    trial = receipt["trial"]
    require(len(progress) == plan["logical_updates"], "progress length differs")
    cumulative = 0
    update_count = 0
    max_objective_residual = 0
    positive_relation = 0
    tap = []
    for step, (event, dose) in enumerate(zip(progress, plan["per_update_targets"]), 1):
        result = event["result"]
        cumulative += dose
        update_count += bool(result["optimizer_applied"])
        require(event["step"] == step and event["owned_tokens_so_far"] == cumulative, "progress ownership differs")
        require(result["valid_targets"] == dose and event["applied_updates"] == update_count, "applied dose differs")
        beta = trial["beta"]
        expected = ((1-beta)*result["task_ce_sum"] + beta*result["kd_sum"])/dose
        relation = result["relation"]
        if trial["family"] == "ordinary_kd":
            require(relation is None, "unexpected relation for ordinary KD")
        else:
            count = len(relation["keys"])
            require(1 <= count <= 4 and relation["pairs"] == [v for v in EDGES if v[1]<count], "different relation geometry")
            tap.append({k:relation[k] for k in ("keys","pairs")})
            require(len({key["sample_id"] for key in relation["keys"]}) == 1, "misaligned token rows")
            loss = relation["raw_losses"]["relation"]
            require(0 <= loss < math.inf, "invalid Huber discrepancy")
            expected += trial["relation_coefficient"] * loss
            positive_relation += loss > 0
        error = abs(expected - result["objective"])
        max_objective_residual = max(max_objective_residual, error)
        require(math.isclose(expected, result["objective"], abs_tol=3e-6, rel_tol=2e-7), "logged native objective differs from reconstructed scalar")
    require(update_count == receipt["applied_updates"], "terminal update count differs")
    if trial["family"] != "ordinary_kd":
        require(positive_relation > 0, "relation absent across complete trajectory")
        reference = json_bytes((HERE / "relation_schedule.json").read_bytes())[str(trial["seed"])]
        digest = sha(json.dumps(tap, sort_keys=True, ensure_ascii=False, separators=(",",":")).encode())
        require(digest == reference["key_pair_tape_sha256"], "fit token/row/occurrence tape differs")
    return {"progress_updates":len(progress), "positive_relation_steps":positive_relation, "max_objective_residual":max_objective_residual}


def read_job(directory, ref, owner, source):
    raw_setup = (directory / "setup.json").read_bytes()
    raw_receipt = (directory / "receipt.json").read_bytes()
    raw_progress = (directory / "progress.jsonl").read_bytes()
    setup = json_bytes(raw_setup)
    receipt = json_bytes(raw_receipt)
    role = setup["identity"]
    require(directory.name == role["job_id"] == receipt["job_id"], "path and job ID disagree")
    require(receipt["runtime"]["gpu"] == setup["runtime"]["gpu"] == owner["device"] == DEVICE, "wrong physical device")
    require(setup["runtime"]["source_commit"] == receipt["runtime"]["source_commit"] == source, "wrong measured checkout")
    require(role["calibration_sha256"] == ref["laptop_calibration"]["receipt_sha256"], "wrong prior device calibration")
    row = verify_native(receipt, role, ref, device=DEVICE)
    require(row["matches_laptop_seed_init"], "different matched study initialization")
    require(sha(raw_receipt) not in {h["receipt"] for h in ref["laptop_native_training"]}, "historical receipt supplied for new run")
    require(re.fullmatch("[0-9a-f]{64}", receipt["final_model_tensor_sha256"]) is not None, "invalid final model digest")
    model_sha = file_digest(directory / "student.latest.pt")
    require(model_sha == receipt["checkpoint_sha256"], "terminal checkpoint differs")
    require(setup["identity"]["optimizer"] == {"lr":5e-5, "weight_decay":.01,"betas":[.9,.999],"eps":1e-8}, "optimizer differs")
    events = [json_bytes(line) for line in raw_progress.splitlines() if line]
    diagnostics = check_progress(receipt,events,ref["schedules"][str(row["seed"])])
    return {**row, **diagnostics, "setup_sha256":sha(raw_setup), "receipt_sha256":sha(raw_receipt),
            "progress_sha256":sha(raw_progress), "checkpoint_sha256":model_sha, "final_tensor":receipt["final_model_tensor_sha256"],
            "scoring_attention":receipt["development"]["attention_execution"], "score_precision":receipt["development"]["nll_precision"],
            "prior_run_wall_s":receipt["prior_run_measured_wall_s"], "applied_updates":receipt["applied_updates"],
            "documents":len(receipt["development"]["documents"]),
            "diagnostic_equal_article_mean_nll":math.fsum(d["nll_sum"]/d["owned_targets"] for d in receipt["development"]["documents"])/len(receipt["development"]["documents"])}


def enrollment(directory, source):
    owner = json_bytes(subprocess.check_output(["git","show",OWNER+":handoff/wiki4080/FIT-OWNER.json"]))
    ref = json_bytes((HERE / "input_reference.json").read_bytes())
    queue = json_bytes((directory/"registered-queue.json").read_bytes())
    require(source == owner["runner_base"] == queue["base_source_commit"] == ref["runner"], "native runner changed")
    launch = [json_bytes(v) for v in (directory/"launches.jsonl").read_bytes().splitlines()]
    require(bool(launch), "no observed launch")
    for segment in launch:
        require(segment["ownership_transfer_commit"] == OWNER and segment["device"]["name"] == DEVICE and segment["execution_id"] == directory.name == owner["execution_id"], "different owner or device")
        require(segment["runner_base"] == source and segment["new_calibration_updates"] == 0, "wrong runtime or calibration")
        launch_code = subprocess.check_output(["git","show",segment["launcher_commit"]+":workstreams/experiments/milestone1/four_w2.py"])
        require(sha(launch_code) == segment["launcher_sha256"], "launcher content hash differs")
    require(queue["expected_input_commit"] == ref["input_ref"] and queue["registered_input_release_sha256"] == ref["release_hash"], "different input release")
    require(queue["teacher_source"] == ref["teacher"] and queue["protected_lane_access"] is False, "different teacher or data scope")
    require(queue["calibration_receipt_sha256"] == ref["laptop_calibration"]["receipt_sha256"], "different prior calibration")
    rows = queue["rows"]
    require(sha(json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()) == queue["queue_sha256"] == launch[-1]["queue_sha256"], "queue digest differs")
    paths = ["src/qrkd","scripts/run_comparative_language.py","scripts/run_language_distillation.py","configs/experiments/base002_registration.json","configs/experiments/base002_language_execution.json","workstreams/reviewer/proto001/design.json"]
    files = subprocess.check_output(["git","ls-tree","-r","--name-only",source,"--",*paths]).decode().splitlines()
    code = queue["source_file_content_hashes"]
    require(set(files) == set(code), "native source file inventory differs")
    for path in files:
        blob = subprocess.check_output(["git","show",source+":"+path])
        require(sha(blob.replace(bytes([13,10]),bytes([10]))) == code[path], "native source file differs")
    require(len(rows) == len(ref["schedules"])*len(owner["arms"]) == 4, "wrong fit count")
    for row,(seed,arm) in zip(rows,((s,a) for s in owner["seeds"] for a in owner["arms"])):
        plan = ref["schedules"][str(seed)]
        require((row["seed"],row["family"],row["slot"]) == (seed,arm["family"],arm["slot"]), "wrong ordered roster")
        require((row["registered_updates"],row["registered_train_owned"],row["schedule_sha256"],row["registered_dev_owned"]) == (plan["logical_updates"],plan["training_targets"],plan["tape_sha256"],ref["development_targets"]), "different training/development plan")
    identity = json_bytes((directory/"study-identity.json").read_bytes())
    require(identity["development_ownership_sha256"] == ref["development_owners_sha256"] and identity["teacher_tensor_sha256"] == ref["teacher_fp16_state_sha256"], "wrong dev ownership or teacher weights")
    return {"owner_ref":OWNER, "experiment":owner["experiment_id"],"execution":owner["execution_id"],"registered_native_runner":source,
            "accelerator":DEVICE,"launcher_commit":launch[0]["launcher_commit"],"launcher_sha256":launch[0]["launcher_sha256"],"gpu_uuid":launch[0]["device"]["uuid"],
            "all_segment_pids":[v["pid"] for v in launch],"queue_sha256":queue["queue_sha256"],"native_source_files_verified":len(files),
            "queue_payload_sha256":file_digest(directory/"registered-queue.json"),"study_identity_sha256":file_digest(directory/"study-identity.json"),
            "retained_calibration_sha256":queue["calibration_receipt_sha256"],"train_dev_only":True}


def audit(directory, source):
    preflight = enrollment(directory, source)
    require(re.fullmatch("[0-9a-f]{40}",source) is not None, "expected exact executable commit")
    raw_owner = subprocess.check_output(["git","show", OWNER+":handoff/wiki4080/FIT-OWNER.json"])
    owner = json_bytes(raw_owner)
    ref = json_bytes((HERE / "input_reference.json").read_bytes())
    require(directory.name == owner["execution_id"], "wrong execution directory")
    require(owner["experiment_id"] == ref["experiment_id"] and owner["expected_input_commit"] == ref["input_ref"] and owner["runner_base"] == ref["runner"], "wrong execution owner")
    implementation_paths = ["src", "scripts/run_comparative_language.py", "configs/experiments/base002_registration.json", "workstreams/reviewer/proto001/design.json"]
    changed = subprocess.check_output(["git","diff","--name-only",ref["runner"],source,"--",*implementation_paths]).decode().splitlines()
    # Surface changes to the scientific implementation for explicit review before aggregation.
    require(not changed, "registered runtime differs in " + ", ".join(changed))
    rows = {}
    for seed in owner["seeds"]:
        for arm in owner["arms"]:
            family, slot = arm["family"], arm["slot"]
            job = f"trial__development__{family}__s{slot}__{seed}"
            candidates = list(directory.rglob(job + "/receipt.json"))
            require(len(candidates) == 1, "expected exactly one terminal receipt for " + job)
            row = read_job(candidates[0].parent, ref, owner, source)
            require(row["method"] == family and row["seed"] == seed, "unexpected file enrollment")
            rows[seed,family] = row
    times = [json_bytes(line) for line in (directory/"segment-exits.jsonl").read_bytes().splitlines()]
    terminal = times[-1]
    require(terminal["status"] == "complete" and terminal["completed"] == 4 and terminal["exit_code"] == 0, "no successful final segment")
    prepare = [json_bytes(line) for line in (directory/"trial-process-cost.jsonl").read_bytes().splitlines()]
    cold = math.fsum(v["active_wall_s"] for v in rows.values()) + terminal["historical_reused_calibration_wall_s"] + math.fsum(v["wall_s"] for v in prepare)
    require(math.isclose(cold, terminal["registered_cold_wall_s"], abs_tol=1e-5), "cold wall accounting differs")
    measured = {"invocations":len(times), "all_invocation_wall_s":math.fsum(v["invocation_all_in_wall_s"] for v in times), "four_fit_active_wall_s":math.fsum(v["active_wall_s"] for v in rows.values()), "current_shared_preparation_wall_s":math.fsum(v["wall_s"] for v in prepare),"historical_calibration_wall_s":terminal["historical_reused_calibration_wall_s"],"registered_cold_wall_s":cold}
    return {"status":"verified_same_device_four_cell", "enrollment":preflight, "time":measured, "owner_ref":OWNER, "owner_sha256":sha(raw_owner),
            "execution":owner["execution_id"],"experiment":ref["experiment_id"], "recorded_source":source,
            "runner":ref["runner"],"remote_desktop_fit_count":0, **summary(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--source",required=True)
    parser.add_argument("--enrollment-only", action="store_true")
    parser.add_argument("--job", help="Check one named terminal cell without computing an aggregate effect")
    args = parser.parse_args()
    if args.job:
        owner = json_bytes(subprocess.check_output(["git","show",OWNER+":handoff/wiki4080/FIT-OWNER.json"]))
        ref = json_bytes((HERE/"input_reference.json").read_bytes())
        require(args.job in {f"trial__development__{arm['family']}__s{arm['slot']}__{seed}" for seed in owner["seeds"] for arm in owner["arms"]}, "unexpected job")
        value = read_job(args.directory/"trial"/args.job, ref, owner, args.source)
    else:
        check = enrollment if args.enrollment_only else audit
        value = check(args.directory,args.source)
    print(json.dumps(value,indent=2))
