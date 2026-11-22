"""Review the submitted EXP-001 raw ledger and the normal verification entry point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main(canonical, producer, fresh):
    source = "0cc39670e9b7ccd384d7711d556dd175c40900cb"
    index = json.loads(subprocess.check_output(["git", "show", source + ":research/evidence/EXP-001_X1.json"]))
    run_ids, rows = [], {}
    raw_file_count = 0
    for record in index["runs"]:
        directory = canonical / record["canonical_path"]
        files = {item.name: sha(item.read_bytes()) for item in directory.iterdir()}
        assert files == record["artifact_sha256"]
        raw_file_count += len(files)
        manifest = read(directory / "manifest.json")
        result = read(directory / "smoke_results.json")
        measured = read(directory / "child_resources.json")
        passed = sum(bool(check["passed"]) for check in result["checks"])
        assert len(result["checks"]) == 10
        assert result["passed"] == (passed == len(result["checks"]))
        assert result["summary"] == manifest["metrics_summary"] == record["metrics_summary"]
        assert result["summary"]["passed"] == passed
        assert measured == manifest["resources"]
        assert 0 < measured["workload_wall_seconds"] <= manifest["execution"]["child_elapsed_wall_seconds"]
        assert 0 <= measured["workload_cpu_seconds"]
        assert measured["peak_resident_memory"]["bytes"] > 0
        assert manifest["execution"]["child_exit_code"] == int(passed < 10)
        run_ids.append(record["run_id"])
        rows[record["run_id"]] = {"passed": passed, "exit": manifest["execution"]["child_exit_code"],
                                  "numeric_sha256": files["smoke_results.json"]}
    assert len(run_ids) == len(set(run_ids)) == 4 and raw_file_count == 28
    fixed = canonical / "artifacts/exp-001-x1-primary-fixed"
    manifest = read(fixed / "manifest.json")
    for path, expected in manifest["code"]["source_files_sha256"].items():
        assert sha((producer/path).read_bytes().replace(b"\r\n", b"\n")) == expected
    cmd = [sys.executable, "-B", "-X", "utf8", str(producer/"scripts/run_instrument.py")]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    def invoke(args, expected):
        done = subprocess.run(cmd + list(map(str, args)), capture_output=True, text=True,
                              env=env, timeout=45)
        if done.returncode != expected:
            raise AssertionError((args, done.returncode, done.stdout, done.stderr))
        return (done.stdout + done.stderr).strip()

    fresh.mkdir(parents=True, exist_ok=False)
    # Deliberate data-integrity fault only in an independent copy.
    changed = fresh / "altered"
    shutil.copytree(fixed, changed)
    assert json.loads(invoke(["verify", changed], 0))["hashes_verified"]
    with (changed/"smoke_results.json").open("ab") as out:
        out.write(b" ")
    rejected = invoke(["verify", changed], 2)
    assert "SHA-256 mismatch: smoke_results.json" in rejected
    replay = fresh / "replay"
    invoke(["replay", fixed, "--output", replay], 0)
    res = read(replay/"manifest.json")
    assert res["replay"]["original_manifest_sha256"] == sha((fixed/"manifest.json").read_bytes())
    assert res["replay"]["numerical_result_sha256_matches"]
    assert sha((replay/"smoke_results.json").read_bytes()) == rows[fixed.name]["numeric_sha256"]
    snapshot = {p.name: sha(p.read_bytes()) for p in replay.iterdir()}
    # Refusing an already allocated output preserves the evidence from that run.
    blocked = invoke(["replay", fixed, "--output", replay], 2)
    assert snapshot == {p.name: sha(p.read_bytes()) for p in replay.iterdir()}
    return {"submission_commit": source, "verified_raw_artifact_count": raw_file_count,
            "archived_runs": rows, "reviewer_replay_exit": 0,
            "reviewer_replay_result": snapshot["smoke_results.json"],
            "modified_result_verify_exit": 2, "modified_result_error": json.loads(rejected)["error"],
            "existing_output_replay_exit": 2, "existing_output_preserved": True,
            "existing_output_reported_error": json.loads(blocked)["error"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("canonical", "producer", "fresh"):
        parser.add_argument(arg, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(main(arguments.canonical.resolve(), arguments.producer.resolve(),
                          arguments.fresh.resolve()), indent=2))
