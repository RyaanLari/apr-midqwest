"""Normal-permissions Windows job containment and signed run/replay witness."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FIX = "b81c347e479c5ddeff448c8837e0dcca883923b8"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    assert os.name == "nt" and subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == FIX
    sys.path.insert(0, str(root / "src"))
    from qrkd.instrumentation import run_child
    out = Path(tempfile.mkdtemp(prefix="qrkd-review-job-x3-"))
    sibling = "import pathlib,time;time.sleep(8);pathlib.Path('sibling.done').write_text('outside')"
    leaf = ("import os,pathlib,sys,time;"
            "print('leaf',os.getpid(),flush=True);print('leaf-error',file=sys.stderr,flush=True);"
            "time.sleep(9);pathlib.Path('escaped').write_text('unexpected')")
    middle = ("import os,subprocess,sys;"
              "print('middle',os.getpid(),flush=True);"
              "subprocess.run([sys.executable,'-B','-c',sys.argv[1]],check=True)")
    parent = ("import os,subprocess,sys;"
              "print('top',os.getpid(),flush=True);"
              "subprocess.run([sys.executable,'-B','-c',sys.argv[1],sys.argv[2]],check=True)")
    outside = subprocess.Popen([sys.executable, "-B", "-c", sibling], cwd=out)
    try:
        timed = run_child([sys.executable,"-B","-c",parent,middle,leaf],out,out,6)
        assert timed["status"] == "timed_out", timed
        ended = timed["termination"]
        assert ended["method"] == "TerminateJobObject" and ended["remaining_processes"] == 0 and ended["total_processes"] >= 3
        stdout, stderr = out/"stdout.log", out/"stderr.log"
        logged = [line.split() for line in stdout.read_text().splitlines()]
        assert [row[0] for row in logged] == ["top", "middle", "leaf"] and len({int(row[1]) for row in logged}) == 3
        assert stderr.read_text().strip() == "leaf-error"
        stdout.rename(out/"tree-out.txt")
        stderr.rename(out/"tree-err.txt")
        assert outside.wait(timeout=20) == 0 and (out/"sibling.done").read_text() == "outside"
    finally:
        if outside.poll() is None:
            outside.terminate()
            outside.wait()
    def run(*args):
        cmd = [sys.executable,"-B","-X","utf8",str(root/"scripts/run_instrument.py"),*map(str,args)]
        got = subprocess.run(cmd,cwd=root,text=True,capture_output=True,timeout=90)
        assert got.returncode == 0, (got.stdout,got.stderr)
    run("run","--output",out/"run","--timeout-seconds",60)
    run("verify",out/"run")
    run("replay",out/"run","--output",out/"replay")
    run("verify",out/"replay")
    a,b = [json.loads((out/k/"manifest.json").read_bytes()) for k in ("run","replay")]
    assert all(m["code"]["commit"] == FIX and m["execution"]["child_exit_code"] == 0 and m["metrics_summary"]["passed"] == 10 for m in (a,b))
    assert a["artifact_sha256"]["smoke_results.json"] == b["artifact_sha256"]["smoke_results.json"] == "ff10726956e78945b68768e9687016fd2cf969384ff6f5a537f30c4baa68cf17"
    assert b["replay"]["original_manifest_sha256"] == digest(out/"run"/"manifest.json")
    time.sleep(5)
    assert not (out/"escaped").exists()
    return {"fix_commit":FIX,"raw_directory":str(out),"termination":ended,"stdout_processes":logged,
            "sibling_outside_job_completed":True,"both_log_renames":True,"delayed_leaf_marker_absent":True,
            "run_replay_passed":[a["metrics_summary"]["passed"],b["metrics_summary"]["passed"]],
            "scientific_result_sha256":a["artifact_sha256"]["smoke_results.json"],
            "artifact_sha256":{str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
