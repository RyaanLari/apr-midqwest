"""Summarize all immutable development cells; final bank access cannot change nominations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

from nominate import compute


def adequate(v):
    return max(v["student_rmse"],v["teacher_rmse"])<=.02 and v["relative"]<=.1 and v["cosine"]>=.95


def summarize(out):
    rows=[]
    for phase in ("validation","late"):
        for file in sorted((out/phase).glob("*.json")):
            d=json.loads(file.read_text())
            r=dict(phase=phase,bank=d["bank"],width=d["width"],method=d["method"],seed=d["seed"],
                   step=d["step"],teacher_sd=d["teacher"]["sd"],student_sd=d["student"]["sd"],
                   teacher_rank=d["teacher"]["effective_rank"],student_rank=d["student"]["effective_rank"],
                   gradient_rms=d["gradient_rms"],teacher_signal=d["signal"]["teacher"],
                   teacher_permuted=d["signal"]["teacher_permuted"],student_signal=d["signal"]["student"],
                   nystrom_teacher_rmse=d["nystrom"]["teacher_rmse"],nystrom_student_rmse=d["nystrom"]["student_rmse"],
                   nystrom_gradient_relative=d["nystrom"]["relative"],nystrom_gradient_cosine=d["nystrom"]["cosine"],
                   nystrom_adequate=adequate(d["nystrom"]),exact_seconds=d["exact_forward_and_raw_vjp_seconds"],
                   peak_process_working_set_bytes=d["peak_process_working_set_bytes"],wall_seconds=d["wall_seconds"])
            for k,b in d["classical"].items():
                r[k+"_teacher"]=b["signal"]["teacher"]
                r[k+"_student"]=b["signal"]["student"]
                r[k+"_gradient_rms"]=b["raw_vjp_rms"]
                r[k+"_seconds"]=b["elapsed_seconds"]
            rows.append(r)
    assert len(rows)==72
    nom=json.loads((out/"nomination.json").read_text())
    assert json.loads(json.dumps(compute(out)))==nom
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("target",type=Path)
    args=p.parse_args()
    rows=summarize(args.directory)
    with args.target.open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,list(rows[0].keys()))
        writer.writeheader();writer.writerows(rows)
    print("Wrote",len(rows),"cells")
