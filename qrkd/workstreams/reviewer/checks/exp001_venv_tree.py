"""Independent Windows venv timeout-tree witness and normal run/replay of the fixed commit."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import psutil

FIX="5758af6e2bb2f986ffdbe664b22c24d6d1f1066f"


def h(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root,out=map(Path,sys.argv[1:3])
    root=root.resolve(); out=out.resolve()
    assert os.name=="nt"
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()==FIX
    sys.path.insert(0,str(root/"src"))
    from qrkd.instrumentation import run_child
    out.mkdir(parents=True,exist_ok=False)
    life=out/"tree";life.mkdir()
    token=uuid.uuid4().hex
    # Both real interpreter levels bypass top-level output capture and inherit
    # the instrument under test's two file handles. The innermost process
    # commits its creation timestamp and schedules a late completion marker.
    inner=("import json,os,pathlib,sys,time,psutil; "
           "p=psutil.Process(); now=time.time(); "
           "pathlib.Path('inner.json').write_text(json.dumps([p.pid,p.create_time(),now+16,sys.argv[1]])); "
           "print(sys.argv[1],flush=True); print(sys.argv[1],file=sys.stderr,flush=True); "
           "time.sleep(16); pathlib.Path('late.marker').write_text(sys.argv[1]);")
    outer=("import json,os,pathlib,sys,subprocess,psutil; p=psutil.Process(); "
           "pathlib.Path('outer.json').write_text(json.dumps([p.pid,p.create_time()])); "
           "subprocess.run([sys.executable,'-s','-B','-X','utf8','-c',sys.argv[1],sys.argv[2]],check=True)")
    timed=run_child([sys.executable,"-s","-B","-X","utf8","-c",outer,inner,token],life,life,10.)
    assert timed["status"]=="timed_out" and timed["termination"]=={"method":"taskkill /T /F","exit_code":0},timed
    parent=json.loads((life/"outer.json").read_bytes()); leaf=json.loads((life/"inner.json").read_bytes())
    assert leaf[3]==token
    for pid,birth in [parent,leaf[:2]]:
        try:
            p=psutil.Process(pid)
            assert p.create_time()!=birth or not p.is_running()
        except psutil.NoSuchProcess:
            pass
    for name in ("stdout.log","stderr.log"):
        path=life/name
        assert path.read_text().strip()==token
        path.rename(life/("released-"+name))
    def command(*args):
        p=subprocess.run([sys.executable,"-B","-X","utf8",str(root/"scripts/run_instrument.py"),*map(str,args)],
                         cwd=root,text=True,capture_output=True,timeout=150)
        if p.returncode!=0:
            raise RuntimeError((p.returncode,p.stdout,p.stderr))
        return json.loads(p.stdout)
    command("run","--output",out/"diagnostic","--timeout-seconds",60)
    command("verify",out/"diagnostic")
    command("replay",out/"diagnostic","--output",out/"replay")
    command("verify",out/"replay")
    for name in ("diagnostic","replay"):
        row=json.loads((out/name/"manifest.json").read_bytes())
        assert row["execution"]["status"]=="succeeded" and row["execution"]["termination"] is None
        assert row["code"]["commit"]==FIX and row["metrics_summary"]["passed"]==10
        assert h(out/name/"smoke_results.json")==row["artifact_sha256"]["smoke_results.json"]
    original=json.loads((out/"diagnostic"/"manifest.json").read_bytes())
    replay=json.loads((out/"replay"/"manifest.json").read_bytes())
    assert replay["replay"]["original_manifest_sha256"]==h(out/"diagnostic"/"manifest.json")
    assert replay["replay"]["numerical_result_sha256_matches"]
    assert original["artifact_sha256"]["smoke_results.json"]=="ff10726956e78945b68768e9687016fd2cf969384ff6f5a537f30c4baa68cf17"
    time.sleep(max(0,leaf[2]+.2-time.time()))
    assert not (life/"late.marker").exists()
    result={"fixed_commit":FIX,"timeout":timed,"top_interpreter_pid":parent[0],"inner_interpreter_pid":leaf[0],
            "birth_identity_absent_for_both":True,"distinct_log_handles_renamed":2,
            "late_marker_absent_after_deadline":True,"diagnostic_exit":0,"replay_exit":0,"passed_per_run":10,
            "numerical_sha256":original["artifact_sha256"]["smoke_results.json"],
            "original_manifest_sha256":h(out/"diagnostic"/"manifest.json"),"replay_manifest_sha256":h(out/"replay"/"manifest.json")}
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
