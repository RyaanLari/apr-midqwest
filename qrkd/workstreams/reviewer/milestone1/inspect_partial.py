"""Adjudicate the immutable partial handoff by reading its Git blobs as data."""
import csv
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from inspect_bundle import json_bytes, require, sha

HERE = Path(__file__).resolve().parent
REF = "649ffa7bbcd17a4c73b4b39adb714b9ae8122650"
BASE = "handoff/wiki4080/results/"


def git(*args):
    return subprocess.check_output(["git", *args])


def named_commit(ref, path):
    return git("show", ref + ":" + path)


def audit():
    reference = json_bytes((HERE / "input_reference.json").read_bytes())
    expected_input = reference["input_ref"]
    runner = reference["runner"]
    raw_index = named_commit(REF, BASE + "PAYLOAD-SHA256.json")
    index = json_bytes(raw_index)["files"]
    tree = {v.removeprefix(BASE) for v in git("ls-tree", "-r", "--name-only", REF, BASE).decode().splitlines()}
    require(tree == set(index) | {"PAYLOAD-SHA256.json"}, "manifest does not cover the frozen subtree")
    payload = {name: named_commit(REF, BASE + name) for name in index}
    for name, data in payload.items():
        require(index[name] == {"bytes": len(data), "sha256": sha(data)}, "invalid member " + name)
    require("COMPLETE.json" not in tree and "PARTIAL.json" in tree, "not the expected partial handoff")
    partial = json_bytes(payload["PARTIAL.json"])
    return_input = json_bytes(payload["input-verification.json"])
    env = json_bytes(payload["environment.json"])
    manifest = json_bytes(payload["trial-manifest.json"])
    model = json_bytes(payload["model-verification.json"])
    marker = partial["launcher_and_trial_manifest_commit"]
    for name in ("launcher.py", "trial-manifest.json"):
        require(payload[name] == named_commit(marker, BASE + name), "launcher or trial selection changed")
    for name in ("src", "scripts", "configs/experiments", "workstreams/reviewer/proto001/design.json"):
        require(not git("diff", "--name-only", runner, REF, "--", name), "runtime drift " + name)
    require(partial["experiment"] == env["experiment"] == manifest["experiment_id"] == reference["experiment_id"], "wrong owner")
    require(partial["runner_base"] == manifest["runner_base"] == runner, "different runner")
    require(env["rtx_4080_detected"] is False and env["torch_cuda_device_count"] == 1, "different device result")
    driver_gpu = env["nvidia_gpus"][0]["name"]
    require(driver_gpu == env["cuda_tensor_check"]["device_name"] == "NVIDIA GeForce RTX 4070 Laptop GPU", "device names differ")
    require(env["cuda_tensor_check"]["result"] == [[5, 11], [11, 25]], "CUDA witness differs")
    require(sha(named_commit(runner, env["lock"])) == env["lock_sha256"], "different environment lock")
    require(env["locked_package_count"] == 32 and env["locked_version_deviations"] == {}, "different environment")
    registered = named_commit(runner, "configs/experiments/base002_registration.json")
    register = json_bytes(registered)
    design = named_commit(runner, register["design_path"])
    def content_digest(blob):
        return sha(json.dumps(json_bytes(blob), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
    require(content_digest(registered) == manifest["registration_sha256"] and content_digest(design) == manifest["design_sha256"], "trial provenance")
    collector = "handoff/wiki4080/INPUTS-READY.json"
    ready_bytes = named_commit(expected_input, collector)
    ready = json_bytes(ready_bytes)
    pack = named_commit(expected_input, ready["zip_path"])
    require(sha(ready_bytes) == return_input["ready_manifest_sha256"] and sha(pack) == return_input["zip_sha256"] == reference["verified_zip"], "input pack differs")
    require(return_input["fetched_commit"] == partial["input_branch_tip_fetched"] == expected_input, "external input reference differs")
    require(ready["members"] == return_input["members"], "external reported input members differ")
    require(manifest["ledger_manifest_sha256"] == reference["release_hash"], "split ledger differs")
    with ZipFile(io.BytesIO(pack)) as archive:
        acqfile = next(v for v in ready["members"] if v["path"].endswith("acquisition.json"))
        require(sha(archive.read(acqfile["path"])) == model["acquisition_sha256"], "teacher acquisition differs")
    require(model["revision"] == reference["teacher"]["revision"], "teacher revision differs")
    returned_model = {v["name"]:v for v in model["files"]}
    require(returned_model["model.safetensors"]["sha256"] == reference["teacher"]["sha256"] and returned_model["tokenizer.json"]["sha256"] == reference["tokenizer_sha256"], "teacher or tokenizer differs")
    require(partial["status"] == "PARTIAL" and partial["planned_count"] == 4 and partial["calibration_status"] == "not_started", "partial status")
    require(all(partial[name] == 0 for name in ("started_count", "completed_count", "attempted_updates", "applied_updates", "setup_receipt_count", "terminal_receipt_count")), "unexpected measured work")
    require(partial["experiment_wall_seconds"] is None and partial["retained_student_checkpoints"] == [], "unexpected measurements")
    trials = list(csv.DictReader(io.StringIO(payload["trials.csv"].decode())))
    expected = {(s,f,k) for s in (104729,104759) for f,k in (("ordinary_kd",3),("trig_r1",0))}
    require(len(trials) == len(manifest["trials"]) == 4, "different trial count")
    require({(int(t["seed"]), t["family"], int(t["slot"])) for t in trials} == expected, "incorrect CSV roster")
    require({(t["seed"], t["family"], t["slot"]) for t in manifest["trials"]} == expected, "incorrect registered roster")
    for trial in manifest["trials"]:
        weight = .025 if trial["family"] == "trig_r1" else 0
        require((trial["temperature"],trial["beta"],trial["relation_coefficient"],trial["scale"]) == (2,.5,weight,1), "incorrect objective")
    for row in trials:
        require(row["status"] == "not_started" and all(row[k] == "0" for k in ("attempted_updates","applied_updates","training_tokens")), "unexpected dose")
        require(all(row[k] == "" for k in ("development_tokens","mean_nll","perplexity","active_wall_s","checkpoint_path","checkpoint_sha256")), "unexpected scored data")
    differences = partial["paired_qrkd_minus_kd_mean_dev_nll"]
    require({v["seed"] for v in differences} == {104729,104759} and all(v["difference"] is None for v in differences), "unmeasured contrast was filled")
    return {
        "result_commit":REF, "partial_sha256":sha(payload["PARTIAL.json"]),
        "payload_index_sha256":sha(raw_index), "all_payloads":index,
        "frozen_launcher":marker, "verified_input_commit":expected_input,
        "input_archive":sha(pack), "registered_runner":runner, "owner":partial["experiment"],
        "expected_device":"NVIDIA GeForce RTX 4080", "observed_device":driver_gpu,
        "physical_memory_mib":env["nvidia_gpus"][0]["memory_mib"], "trial_roster":manifest["trials"],
        "external_fit_count":0, "applied_updates":0, "external_calibration":"not_started",
        "per_seed_qrkd_minus_kd_nll":{str(v["seed"]):v["difference"] for v in differences},
        "desktop_trial_wall_s":None, "independent_input_pin_match":True,
        "recommendation":"Accept the partial operational report; the desktop student comparison is unmeasured."
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
