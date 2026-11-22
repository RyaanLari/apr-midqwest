"""Execute frozen SPEC-001 synthetic fixtures and retain run evidence."""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"),str(ROOT / "tests")]

import argparse
import io
import json
import platform
import subprocess
import time
import unittest
from datetime import datetime, timezone

import torch
from test_feature_correspondence import FeatureCorrespondence

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    targets = [args.out / "metrics.json", args.out / "run.json", args.out / "checks.txt"]
    if any(p.exists() for p in targets):
        raise SystemExit("Supply a fresh output directory to preserve prior runs")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    begin = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    cpu_start = time.process_time()
    log = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FeatureCorrespondence)
    result = unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    cpu, wall = time.process_time()-cpu_start, time.perf_counter()-start
    success = result.wasSuccessful() and not result.skipped
    header = dict(run_id=args.out.name,task_id="SPEC-001",question_ids=["A03"],
        protocol_id="SPEC-001-S1",evidence="CPU numerical fixtures",timestamp_start_utc=begin,
        timestamp_end_utc=datetime.now(timezone.utc).isoformat(),
        code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        tracked_status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],
                                              cwd=ROOT,text=True).splitlines(),
        python=sys.version,host=platform.platform(),torch=torch.__version__,
        torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
        device="cpu",dtype="float64 (derivatives); validation-only inputs include float32",
        seeds=[],pid=os.getpid(),test_seconds=wall,test_process_cpu_seconds=cpu,
        checks_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),exit_status=0 if success else 1)
    for path, data in zip(targets[:2],[FeatureCorrespondence.observations,header]):
        path.write_bytes((json.dumps(data,sort_keys=True,indent=2)+"\n").encode("utf-8"))
    targets[2].write_bytes(log.getvalue().encode("utf-8"))
    print(log.getvalue(),flush=True)
    raise SystemExit(header["exit_status"])

if __name__ == "__main__":
    main()
