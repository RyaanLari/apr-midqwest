"""Serialized matched fresh-process benchmark; workers bind one CPU before importing Torch."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import psutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CFG=json.loads((ROOT/"research/protocols/TN-004-v1.json").read_text())
ENV={**os.environ,"MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}


def write(path,record):
    path.write_bytes((json.dumps(record,indent=2,allow_nan=False)+"\n").encode())


def utc():
    return datetime.now(timezone.utc).isoformat()


def cpu_snapshot():
    totals={}
    for proc in psutil.process_iter(["pid","name","cpu_times"]):
        try:
            clock=proc.info["cpu_times"]
            if clock:
                totals[proc.pid]=(proc.info["name"],clock.user+clock.system)
        except (psutil.Error,AttributeError):
            pass
    return totals


def affinity(path):
    allowed=psutil.Process().cpu_affinity()
    samples=[psutil.cpu_percent(interval=.25,percpu=True) for _ in range(5)]
    means=[statistics.mean(s[k] for s in samples) for k in range(len(samples[0]))]
    core=min(allowed,key=lambda i:(means[i],i))
    record={"utc":utc(),"eligible":allowed,"samples_percent":samples,"means_percent":means,"selected":core}
    write(path/"affinity.json",record)
    print(json.dumps(record))


def worker(method,mode,n,core):
    proc=psutil.Process()
    proc.cpu_affinity([core])
    import torch
    from workload import BACKENDS,signature,specification,workload
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,p,c,_=workload(n)
    spec=specification(n,mode)
    impl=BACKENDS[method]
    samplehash=signature(x,p,c)
    probe6,p6,w6,_=workload(6)
    s6=specification(6,"f1")
    def calibration():
        block=[]
        for _ in range(4):
            leaf=probe6.detach().requires_grad_()
            t=time.perf_counter_ns()
            out=BACKENDS["analytic"].pair_values(leaf,p6,s6)
            torch.autograd.grad(out.values,leaf,w6)
            block.append((time.perf_counter_ns()-t)/1e9)
        return statistics.median(block[1:])
    def memory():
        m=proc.memory_info()
        return {"rss":m.rss,"peak_wset":m.peak_wset,"private":m.private}
    def call(sample=False):
        leaf=x.detach().requires_grad_()
        t0=time.perf_counter_ns()
        out=impl.pair_values(leaf,p,spec)
        t1=time.perf_counter_ns()
        fwd_mem=memory() if sample else None
        t2=time.perf_counter_ns()
        g,=torch.autograd.grad(out.values,leaf,c)
        t3=time.perf_counter_ns()
        assert torch.isfinite(g).all() and torch.isfinite(out.values).all()
        return {"forward_s":(t1-t0)/1e9,"backward_s":(t3-t2)/1e9,
                "combined_s":((t1-t0)+(t3-t2))/1e9},fwd_mem,out.metadata
    psutil.cpu_percent(percpu=True)
    psutil.cpu_percent()
    host_before=cpu_snapshot()
    baseline=memory()
    start=utc()
    begin=time.perf_counter()
    cpu_start=time.process_time()
    cold,forward_mem,meta=call(True)
    complete_mem=memory()
    early=calibration()
    call()
    warm=[[call()[0] for _ in range(CFG["calls_per_block"])] for _ in range(CFG["warm_blocks"])]
    late=calibration()
    elapsed=time.perf_counter()-begin
    cpu=time.process_time()-cpu_start
    end_mem=memory()
    busy=psutil.cpu_percent(percpu=True)
    all_busy=psutil.cpu_percent()
    host_after=cpu_snapshot()
    other=[{"name":name,"pid":pid,"cpu_s":total-host_before[pid][1]}
           for pid,(name,total) in host_after.items() if pid in host_before and
           pid not in (0,proc.pid) and name==host_before[pid][0] and total>host_before[pid][1]]
    return {"method":method,"mode":mode,"n":n,"start_utc":start,"end_utc":utc(),"pid":proc.pid,
            "workload_sha256":samplehash,"affinity":proc.cpu_affinity(),"torch":torch.__version__,
            "torch_threads":torch.get_num_threads(),"interop":torch.get_num_interop_threads(),
            "cpu_logical":psutil.cpu_count(),"cpu_model":platform.processor(),"cpu_session_s":cpu,
            "elapsed_session_s":elapsed,"host_cpu_pct":all_busy,"selected_cpu_pct":busy[core],
            "other_processes_top_cpu":sorted(other,key=lambda v:-v["cpu_s"])[:6],
            "memory":{"baseline":baseline,"after_cold_forward":forward_mem,"after_cold_reverse":complete_mem,"end":end_mem},
            "early_calibration_s":early,"late_calibration_s":late,"cold":cold,"warm":warm,"metadata":meta,
            "warm_medians":{k:statistics.median(statistics.median(row[k] for row in block) for block in warm)
                            for k in ["forward_s","backward_s","combined_s"]}}


def supervise(path):
    gate=json.loads((path/"accuracy.json").read_bytes())
    assert gate["gate"]=="passed"
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    assert gate["code"]==head
    core=json.loads((path/"affinity.json").read_bytes())["selected"]
    groups=[(n,mode) for n in CFG["widths"] for mode in CFG["kernels"]]
    random.Random(9767).shuffle(groups)
    plan=[]
    for i,(n,mode) in enumerate(groups):
        methods=[m for m in CFG["backends"] if m!="dense" or n<=CFG["dense_limit"]]
        shift=i%len(methods)
        plan.extend((m,mode,n) for m in methods[shift:]+methods[:shift])
    assert len(plan)==39
    (path/"cells").mkdir(exist_ok=False)
    record={"protocol":CFG["id"],"code":head,"core":core,"start_utc":utc(),"plan":plan,"cells":[]}
    for ix,(method,mode,n) in enumerate(plan):
        args=[sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"worker",method,mode,str(n),str(core)]
        t=time.perf_counter()
        try:
            cmd=subprocess.run(args,env=ENV,capture_output=True,timeout=100)
            exitcode=cmd.returncode
            payload=json.loads(cmd.stdout) if exitcode==0 else {}
            stderr=cmd.stderr.decode(errors="replace")
        except subprocess.TimeoutExpired as exc:
            exitcode="timeout"
            payload={}
            stderr=str(exc)
        entry={"index":ix,"method":method,"mode":mode,"n":n,"exit":exitcode,
               "parent_launch_to_reap_s":time.perf_counter()-t,"argv":args,"stderr":stderr}
        cell=path/"cells"/f"{ix:02}-{method}-{mode}-{n}.json"
        write(cell,{**entry,"observation":payload})
        entry["file"]=cell.relative_to(path).as_posix()
        entry["sha256"]=hashlib.sha256(cell.read_bytes()).hexdigest()
        record["cells"].append(entry)
        write(path/"timing.json",record)
        print(f"{ix+1}/39 {method} {mode} n={n} exit={exitcode}",flush=True)
    record["end_utc"]=utc()
    write(path/"timing.json",record)
    return int(any(c["exit"]!=0 for c in record["cells"]))


if __name__=="__main__":
    task=sys.argv[1]
    if task=="worker":
        print(json.dumps(worker(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])),allow_nan=False))
    elif task=="select":
        affinity(Path(sys.argv[2]))
    elif task=="run":
        raise SystemExit(supervise(Path(sys.argv[2])))
    else:
        raise SystemExit("usage: select|run OUTPUT, or internal worker METHOD MODE N CORE")
