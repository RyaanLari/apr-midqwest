"""Supplemental evidence signature; no campaign task or question transition."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[3]
PREFIX="workstreams/reproduction/language_cache_review/"
ORIGINAL="d03b53f41e379ddaba4e7d7b8bf7d918f198edbe"
def digest(c,p):return hashlib.sha256(subprocess.check_output(["git","show",f"{c}:{p}"],cwd=ROOT)).hexdigest()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("measurements");a=p.parse_args()
    records=[(ORIGINAL,"workstreams/quantum_extensions/language_teacher_cache/ACCESSION.json"),
      (ORIGINAL,"workstreams/quantum_extensions/reports/COST-001_language_teacher_cache.md"),
      (a.measurements,PREFIX+"results.json"),(a.measurements,"workstreams/reproduction/reports/COST-001_language_cache_review_R1_20261122.md")]
    review={"review_id":"COST-001-E05-teacher-cache-supplement-reproduction-R1-20261122",
       "reviewer_id":"01a20188-2cce-7e81-8618-62c82476ec7f","producer_commit":ORIGINAL,
       "measurement_commit":a.measurements,"reviewed_at":datetime.now(timezone.utc).isoformat(),
       "scope":"Independent engineering assessment of two isolated real WikiText CPU FP32 training batches and host-specific resource scenarios.",
       "finding":"Corroborated complete cached/live/producer optimization parity, an independently reproduced conservative key miss, and the conditional lifetime and timing accounting.",
       "disposition":"Supplement to accepted COST-001 and E05 scope; no canonical status action proposed.",
       "diagnostics":["One cross-runtime cache-key miss was retained and resolved by fresh capture under the new runtime binding.",
          "The independent verifier initially overflowed 32-bit Windows intermediate checkpoint-byte arithmetic; explicit 64-bit and terminal reservations check the corrected results."],
       "evidence":[{"path":p,"sha256":digest(c,p),"commit":c} for c,p in records]}
    (ROOT/PREFIX/"SUPPLEMENTAL-REVIEW.json").write_bytes((json.dumps(review,indent=2)+"\n").encode())
