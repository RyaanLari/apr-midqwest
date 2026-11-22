"""Audit retained EXP-001 bytes and rerun both producer revisions in a local clone."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

INITIAL = "9c103b9205a48b8e2a58286a4c09216b86674284"
FIXED = "f7df44f9fc070e922eb46d84770fcc4d21547323"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_retention(root):
    summary = {}
    for suffix in ("primary", "primary-fixed", "replay", "failure"):
        run_id = "exp-001-x1-" + suffix
        locator = root / "research" / "evidence" / "retained" / (run_id + ".json")
        directory = root / "artifacts" / run_id
        stored, manifest = read(locator), read(directory / "manifest.json")
        assert stored["run_id"] == manifest["run_id"] == run_id
        assert root / stored["canonical_directory"] == directory
        names = {f.name for f in directory.iterdir()}
        assert names == set(stored["files"])
        assert set(manifest["artifact_sha256"]) == names - {"manifest.json"}
        for name, expected in stored["files"].items():
            p = directory / name
            assert p.stat().st_size == expected["bytes"] and sha(p) == expected["sha256"], p
            if name != "manifest.json":
                assert manifest["artifact_sha256"][name] == expected["sha256"], p
        assert manifest["resources"] == read(directory / "child_resources.json")
        assert manifest["metrics_summary"] == read(directory / "smoke_results.json")["summary"]
        summary[suffix] = {
            "locator_sha256": sha(locator), "checked_bytes": sum(f.stat().st_size for f in directory.iterdir()),
            "files": len(names), "manifest_sha256": sha(directory / "manifest.json"),
            "result_sha256": sha(directory / "smoke_results.json"),
            "child_exit": manifest["execution"]["child_exit_code"], "commit": manifest["code"]["commit"],
            "metrics_summary": manifest["metrics_summary"],
        }
    replay = read(root / "artifacts/exp-001-x1-replay/manifest.json")["replay"]
    assert replay["original_manifest_sha256"] == summary["primary-fixed"]["manifest_sha256"]
    assert summary["primary"]["result_sha256"] == summary["primary-fixed"]["result_sha256"] == summary["replay"]["result_sha256"]
    return summary


def process_cpu(child):
    """Read post-exit kernel and user FILETIME counters via the held process handle."""
    query = ctypes.WinDLL("kernel32", use_last_error=True).GetProcessTimes
    query.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    query.restype = wintypes.BOOL
    times = [wintypes.FILETIME() for _ in range(4)]
    if not query(int(child._handle), *(ctypes.byref(t) for t in times)):
        raise ctypes.WinError(ctypes.get_last_error())
    return [((t.dwHighDateTime << 32) | t.dwLowDateTime) / 10_000_000 for t in times[2:]]


def observed_command(clone, args):
    cmd = [sys.executable, "-B", "-X", "utf8", "scripts/run_instrument.py", *map(str, args)]
    start = time.perf_counter()
    with subprocess.Popen(cmd, cwd=clone, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        try:
            stdout, stderr = child.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise
        elapsed = time.perf_counter() - start
        kernel, user = process_cpu(child)
        return {"argv": cmd, "pid": child.pid, "exit": child.returncode, "stdout": stdout,
                "stderr": stderr, "outer_wall_s": elapsed, "lifetime_kernel_s": kernel, "lifetime_user_s": user}


def audit(root, out):
    records = verify_retention(root)
    checkout = Path.cwd()
    out.mkdir(parents=True, exist_ok=False)
    clone = out / "checkout"
    subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout", str(checkout), str(clone)], check=True)
    outputs = {}
    for rev, name, original, expected in [
        (INITIAL, "original-preflight", "primary", 2),
        (FIXED, "corrected-replay", "primary-fixed", 0),
        (FIXED, "strict-control", "failure", 1),
    ]:
        subprocess.run(["git", "-c", "core.autocrlf=true", "checkout", "--detach", rev], cwd=clone, check=True)
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=clone, text=True).strip() == rev
        archive = root / "artifacts" / ("exp-001-x1-" + original)
        target = out / name
        args = (["run", "--config", archive / "resolved_config.json"] if expected == 1
                else ["replay", archive])
        record = observed_command(clone, [*args, "--output", target])
        outputs[name] = record
        assert record["exit"] == expected, record
        if expected == 2:
            assert "protocol differs" in record["stderr"] and not target.exists()
            record["output_directory_created"] = target.exists()
            continue
        raw = read(target / "manifest.json")
        assert raw["code"]["commit"] == rev and raw["code"]["dirty"] is False
        assert raw["execution"]["child_exit_code"] == expected
        assert sha(target / "smoke_results.json") == records[original]["result_sha256"]
        assert raw["metrics_summary"] == records[original]["metrics_summary"]
        assert raw["resources"]["peak_resident_memory"]["bytes"] > 0
        if expected == 0:
            assert raw["replay"]["original_manifest_sha256"] == records[original]["manifest_sha256"]
        record.update({"worker_manifest": raw, "output_sha256": {
            p.name: sha(p) for p in target.iterdir()}})
    direct = out / "direct-worker"
    direct.mkdir()
    shutil.copyfile(root / "artifacts/exp-001-x1-primary-fixed/resolved_config.json",
                    direct / "resolved_config.json")
    measured = observed_command(clone, ["_worker", direct])
    lifetime = measured["lifetime_kernel_s"] + measured["lifetime_user_s"]
    reported = read(direct / "child_resources.json")
    assert measured["exit"] == 0
    assert sha(direct / "smoke_results.json") == records["primary-fixed"]["result_sha256"]
    assert 0 <= reported["workload_cpu_seconds"] <= lifetime
    assert 0 < reported["workload_wall_seconds"] <= measured["outer_wall_s"]
    measured.update({"worker_resources": reported, "output_sha256": {p.name: sha(p) for p in direct.iterdir()}})
    outputs["direct-worker"] = measured
    return {"audit": "EXP-001-TN-001", "utc_finished": datetime.now(timezone.utc).isoformat(),
            "auditor_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "host": platform.platform(), "interpreter": sys.version, "canonical_root": str(root),
            "retention": records, "runs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical_root", type=Path)
    parser.add_argument("fresh_audit_directory", type=Path)
    args = parser.parse_args()
    out = args.fresh_audit_directory.resolve()
    result = audit(args.canonical_root.resolve(), out)
    (out / "audit.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print("Verified retention, both replay outcomes, strict control, and child lifetime CPU.")
