"""Execute frozen EVAL-001 checks and retain observed mutations and run provenance."""
import argparse
from datetime import datetime,timezone
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest

for label in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[label]="1"

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests")]
import numpy as np
import torch
import test_evaluation_fault_oracles as cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    path=parser.parse_args().out
    path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):
        raise SystemExit("Supply a fresh run directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stamp=datetime.now(timezone.utc).isoformat()
    log=io.StringIO()
    cpu=time.process_time()
    start=time.perf_counter()
    suite=unittest.defaultTestLoader.loadTestsFromModule(cases)
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    elapsed=time.perf_counter()-start
    cpu=time.process_time()-cpu
    exit_code=0 if result.wasSuccessful() and not result.skipped else 1
    metadata=dict(task_id="EVAL-001",question_ids=["A02","A04"],protocol_id="EVAL-001-V1",
        run_id=path.name,code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        tracked_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).splitlines(),
        start_utc=stamp,end_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
        platform=platform.platform(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
        device="cpu",threads=1,dtype="float64",seeds=[],wall_seconds=elapsed,cpu_seconds=cpu,
        test_methods=result.testsRun,errors=len(result.errors),failures=len(result.failures),
        skipped=len(result.skipped),exit_status=exit_code)
    data={"language":cases.LanguageFaults.observations,"learning":cases.GradientFaults.observations}
    for name,obj in [("metrics.json",data),("run.json",metadata)]:
        (path/name).write_bytes((json.dumps(obj,indent=2,sort_keys=True)+"\n").encode("utf-8"))
    (path/"checks.txt").write_bytes(log.getvalue().encode("utf-8"))
    print(log.getvalue())
    raise SystemExit(exit_code)


if __name__=="__main__":
    main()
