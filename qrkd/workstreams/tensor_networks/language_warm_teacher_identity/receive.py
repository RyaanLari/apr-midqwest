"""Verify immutable native assignment returns against historical identity and all atomic files."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import subprocess

from permutations_r1 import evaluate

PREFIX = "handoff/language-minilm-v1/peer/w2-warm-teacher-id/"
HISTORICAL = "7af63038322769c6aa2980b8f25debd28cc03484"
OLD_PATH = "handoff/language-minilm-v1/peer/w2-warm-r1-pre/native/result.json"
PIN = "3e56bed815446238871e9485954eeffe118dd09d"
SOURCE = "workstreams/tensor_networks/language_warm_teacher_identity/"
ARCHIVE = "d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def blob(rev, path):
    return subprocess.check_output(["git", "show", rev + ":" + path])


def compare_observed(expected, actual):
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(compare_observed(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(compare_observed(a, b) for a, b in zip(expected, actual))
    if isinstance(expected, float):
        return isclose(expected, actual, abs_tol=5e-12, rel_tol=1e-12)
    return expected == actual


def receive(rev):
    rev = subprocess.check_output(["git", "rev-parse", "--verify", rev + "^{commit}"], text=True).strip()
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", rev, PREFIX], text=True).splitlines()
    raw = {p[len(PREFIX):]:blob(rev, p) for p in paths}
    def read(suffix):
        names = [p for p in raw if p == suffix or p.endswith("/"+suffix)]
        check(len(names) == 1, "Expected one " + suffix)
        return json.loads(raw[names[0]])
    old_bytes = blob(HISTORICAL, OLD_PATH)
    check(sha256(old_bytes).hexdigest()=="b936eafcf8641b36e49f9c050aff987960418eb72e4b9008c64c93f1a9053c2b", "Historical reference SHA")
    old = json.loads(old_bytes)
    field, original, process, outer = (read(k) for k in ("gram.json","permutation.json","PROCESS.json","outer.json"))
    check(field["original_warm_result_sha256"] == sha256(old_bytes).hexdigest(), "Historical return binding")
    check(process["checkpoint_sha256_before"] == old["source_checkpoint_sha256_after"] == ARCHIVE, "Wrong archive")
    check(outer["termination_reason"] is None and outer["exit_code"] == 0 and outer["active_at_exit"] == 0, "Incomplete job")
    check(outer["affinity_cpu"] == 0 and process["observed_affinity"] == field["affinity"] == [0] and process["thread_count"] == 1, "Affinity/threads")
    check(all(x=="1" for x in outer["numerical_thread_environment"].values()), "Thread environment")
    check(outer["outer_wall_s"] < outer["wall_max_s"] == 150 and outer["peak_job_committed_bytes"] <= outer["hard_job_commit_limit_bytes"] < 5905580032, "Job cap")
    check(process["native_interpreter_pid"] == field["pid"] and field["cuda_initialized"] is False and field["model_updates"] == field["development_scores"] == 0, "Wrong identity or operation")
    execution, terminal = read("EXECUTION.json"), read("NATIVE-RETURN.json")
    checkpoint = field["source_checkpoint"]
    check(execution["checkpoint_sha256_after"] == checkpoint["archive_sha256"] == ARCHIVE, "Post-run archive differs")
    check(checkpoint["step"] == 127 and checkpoint["unique_parameter_elements"] == 30339456 and checkpoint["cpu_rng_restored_for_replay"], "Warmed actor")
    check(checkpoint["student_tensor_sha256"] == "d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20", "Warmed model identity")
    for files in (execution["files"], terminal["native_files"]):
        for name, entry in files.items():
            data = raw["native/"+name]
            check(entry["bytes"] == len(data) and entry["sha256"] == sha256(data).hexdigest(), "Native inventory mismatch")
    for f in ("capture.py","permutations_r1.py"):
        check(sha256(blob(PIN, SOURCE+f)).hexdigest()==process["source"][f]["sha256"],"Source binding")
    for k,(r,h) in enumerate(zip(field["anchors"],old["anchors"],strict=True)):
        check(r==read(f"anchor-{k+128}.json"),"Partial and final field disagree")
        check(r["anchor_step"] == h["scientific_step"] == 128+k and r["batch_sha256"]==h["batch_sha256"] and r["owned"]==h["owned_B4"],"Anchor identity")
        check(r["positions"]==[63,84,105,126] and r["pair_indices"]==[[0,1],[1,2],[0,1],[2,3]] and r["edge_multiplicity"]==[2,1,1],"Layout")
    verified = evaluate(field, old)
    check(compare_observed(verified, original),"Local and native permutation tables disagree")
    assignments = verified["permutations"]
    correct = assignments[0]["anchors"]
    all_positive = [a for a in assignments if all(r["cosine"] is not None and r["cosine"]>0 for r in a["anchors"])]
    def max_error(k_new,k_ref,relative):
        return max(abs((v[k_new]/h["full"][k_ref]-1) if relative else (v[k_new]-h["full"][k_ref])) for v,h in zip(correct, old["anchors"],strict=True))
    return {"remote":rev,"registration":"4ad6b7ff9b32c4b5b598f2e18b39eac5b947ad95",
            "sha256":{p:sha256(v).hexdigest() for p,v in raw.items()},
            "signed_source":PIN,"prior_result_sha256":sha256(old_bytes).hexdigest(),
            "pid":field["pid"],"commit_peak_bytes":outer["peak_job_committed_bytes"],"wall_s":outer["outer_wall_s"],
            "start":outer["start_utc"],"end":outer["finished_utc"],"all_positive_assignments":len(all_positive),
            "all_positive_derangements":sum(r["fixed"]==0 for r in all_positive),
            "identity_l2_relative_max_error":max_error("relation_l2","relation_lambda4_l2",True),
            "ordinary_l2_relative_max_error":max_error("ordinary_l2","ordinary_l2",True),
            "identity_cosine_absolute_max_error":max_error("cosine","signed_cosine",False),
            "identity_anchor_metrics":correct,
            "min_gram_eigenvalues":[x["eigenvalues"][0] for x in verified["PSD"]],
            "duplicate_linf_max":max(x["duplicated_edge_null_linf"] for x in verified["PSD"]),
            **{k:v for k,v in verified.items() if k not in ("permutations","PSD")}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("return_commit");parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=receive(args.return_commit)
    data=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("xb") as f:
            f.write(data.encode())
    print(data)
