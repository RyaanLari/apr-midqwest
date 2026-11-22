# APX-002 independent replay handoff

From the assigned reproduction worktree, use the canonical project-local CPU interpreter with one thread and the pinned producer Git objects available. The snapshot helper materializes verified producer source files inside the fresh raw output. Use a fresh path for each JSON. The original protected split is unused.

```powershell
$env:PYTHONPATH='src'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$py='C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$canon='C:\Users\Ryaan\Desktop\qrkd'
(Get-Process -Id $PID).ProcessorAffinity=[IntPtr]4
& $py -s -B -X utf8 -m workstreams.reproduction.apx002_review.trajectory $canon artifacts/apx-review-replay
& $py -s -B -X utf8 -m workstreams.reproduction.apx002_review.table $canon artifacts/apx-review-replay/table.json
```

The successful original artifacts are `artifacts/APX-002-review-R1S2-20261122/trajectory.json` and `artifacts/APX-002-review-R1-20261122/paired-table-final.json`. Exact copies are tracked with the review. Canonical integration and state transitions are the coordinator's responsibility.
