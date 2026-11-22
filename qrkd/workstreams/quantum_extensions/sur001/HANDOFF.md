# SUR-001 handoff • November 22, 2026 UTC

One qualifying case is available to the downstream SUR-002 comparison, MNIST/EXT-YZ3-F-v1 with 16 fit-only landmarks. It has a negative CPU cost frontier against the fast exact kernel at the registered batch. The other three bank/target cells have empty selections. Independent adjudication and canonical retention belong to the coordinator and reviewer. No jobs remain active. [Report](../reports/SUR-001_D1.md) · [Evidence inventory](../../../research/evidence/SUR-001-D1.json)

The original raw folder in the role worktree is `artifacts/SUR-001-D1-20261122`. Retain all 118 payloads and manifest.json. The manifest SHA-256 is `aafa223f312e78d25e78efc07eb59ca7a3c78a802695941a5220e2cc6182174c`. It includes the paired acquisition arrays, fitted model states, cohort/role IDs, checkpoint errors, selection and late-access receipts, complete cost frontier and conservative setup bounds. A fresh timing run may have different hashes. Freeze its own validation decision in a separate step before late scoring and compare chosen scientific IDs.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$role = 'workstreams/quantum_extensions/sur001'
$target = 'artifacts/SUR-001-D1-replay'
& $py -B -X utf8 "$role/verify.py"
& $py -B -X utf8 "$role/run.py" train --out $target
& $py -B -X utf8 "$role/run.py" validate --out $target
& $py -B -X utf8 "$role/run.py" lock --out $target
$decisionDigest = (Get-FileHash "$target/decision.json" -Algorithm SHA256).Hash.ToLowerInvariant()
& $py -B -X utf8 "$role/run.py" late --out $target --lock $decisionDigest
& $py -B -X utf8 "$role/run.py" costs --out $target
& $py -B -X utf8 "$role/ledger.py" $target
& $py -B -X utf8 "$role/summarize.py" $target
& $py -B -X utf8 "$role/audit.py" $target 'C:\Users\Ryaan\Desktop\qrkd\artifacts'
```

The original late run supplied decision SHA-256 `7731823d29f8f161fcf3c7774ce458cb17cbd907c4bb1e55c96642d39dad5cc9`. The gate reconstructs the complete decision from validation file hashes and metrics. The authenticity check verifies that all counted fit/refresh labels and landmarks came from eligible, partitioned initialization groups, then checks the row memberships and signed choice. Original gains reflect a single model seed per modality. The report specifies further scope limitations.
