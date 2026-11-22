"""Optional bounded CPU verification on the four locked fit-only calibration batches."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0]=[str(HERE.parent/"language_minilm"),str(ROOT/"src")]
import psutil
import torch
from fixture import INIT, SEED, SCHEDULE, build
from qrkd import comparative_language_train as native
from qrkd.training import model_digest
import objective

import adapter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cpu-core",type=int)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    process=psutil.Process()
    if args.cpu_core is not None:
        process.cpu_affinity([args.cpu_core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    begin=perf_counter()
    started=datetime.now(timezone.utc).isoformat()
    config,teacher,student,tape,schedule,sources=build(args.ledger,args.model)
    before=model_digest(student)
    assert before==INIT and schedule["schedule_sha256"]==SCHEDULE and len(tape)==127
    result=adapter.calibrate(native,objective,teacher,student,tape,student.config.eos_token_id,
                             config["native_training"]["language"],config["losses"])
    assert model_digest(student)==before and all(p.grad is None for p in (*student.parameters(),*teacher.parameters()))
    for actual in result["anchors"]:
        i=actual["batch_one_based"]
        assert actual["logical_occurrences"]==16 and len(actual["rows"])==4
        for logged,window in zip(actual["rows"],tape[i-1],strict=True):
            ownership=[[window.first_target-window.start<=pos+1<len(window.ids)
                        for pos in range(len(window.ids)-1)]]
            assert logged["owned_mask"]==ownership
            assert logged["token_ids"]==tuple(window.ids[j] for j in logged["positions"])
    record={"scope":"four registered fit-only gradient batches on CPU, no parameter change",
            "fit_seed":SEED,"initialization_sha256":before,"fit_tape_sha256":SCHEDULE,
            "adapter_sha256_lf":hashlib.sha256(Path(adapter.__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
            "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),
            "verified_inputs":sources,"started_utc":started,"wall_s":perf_counter()-begin,
            "cpu_affinity":process.cpu_affinity(),"training_updates":0,"scores":0,"gpu_calls":0,
            "calibration":result}
    with args.output.open("x",encoding="utf8") as stream:
        stream.write(json.dumps(record,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
