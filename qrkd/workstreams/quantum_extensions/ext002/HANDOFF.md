# EXT-002 S1 handoff | November 22, 2026 UTC

The screen is ready for independent adjudication. The D1/A1/A2 primary decision nominates no methods. No later checkpoint or language row entered that decision. Root owns acceptance, evidence retention and consequent pilot disposition. [Task report](../reports/EXT-002_S1.md) · [Exact file inventory](../../../research/evidence/EXT-002-S1.json)

The original raw directory in this role's worktree is `artifacts/EXT-002-S1-20261122`. Its manifest SHA-256 is `0365792d3e7c6da889c5e4d4f8aef15e34c307781764c00c6b0f29e46f4d7214`. All 76 listed payloads should be retained, plus this manifest. Verify their sizes and SHA-256 digests. The tracked atlas is a byte copy of its CSV. The exact primary nomination SHA-256 is `75e3948849492ee35dae0355fe346f92a6d283782df7206d75ea48494e3cb61b`.

From the role worktree use the project Torch environment. A fresh output directory preserves the original records. Bank readers validate the original canonical manifest digests; `--banks` can name another verified copy of that same storage. The late runner recomputes the decision from its 24 primary cells and checks either the original full decision digest or, on a fresh timing run, its preregistered decision fields against the original scientific digest. A stored full digest includes timing-dependent cell hashes. A distinct scientific decision fails the late guard. The exact guard and scientific replay option were added after the historical jobs to allow fresh timings. They change no scores or scientific criteria.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$target = 'artifacts/EXT-002-S1-independent-replay'
$role = 'workstreams/quantum_extensions/ext002'
& $py -B -X utf8 "$role/run.py" identities --out $target
& $py -B -X utf8 "$role/run.py" validation --out $target
& $py -B -X utf8 "$role/nominate.py" $target
& $py -B -X utf8 "$role/run.py" late --out $target
& $py -B -X utf8 "$role/gradient_sentinel.py" --out $target
& $py -B -X utf8 "$role/summarize.py" $target "$target/atlas.csv"
```

The author previously constructed the registry and producer feature bank. Use an independent reviewer for the primary decision, direct estimator accounting, exact circuit check and raw retention. The original eight-wire projected MNIST cost is higher than the four-wire cells because the ideal joint multinomial uses all 256 possible return strings at width eight. The finite shot and approximation grid is exhausted. No active jobs.
