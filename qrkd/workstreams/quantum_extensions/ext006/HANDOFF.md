# EXT-006 reuse and independent review | November 22, 2026 UTC

All 12 cache/online pairs reached identical final weight hashes. Both deployment settings amortized teacher-target service within one fit, and the shifted setting did not gain complete-fit speed. Check the 384-row prediction arrays, eight stale-input guards and complete lifecycle denominators before accepting E05. The coordinator owns acceptance and the CONF-002 dependency. No jobs remain active. [Report](../reports/EXT-006_R1.md) · [Exact receipts](../../../research/evidence/EXT-006-R1.json)

The role raw folder is `artifacts/EXT-006-R1-20261122`. Keep the 118 payloads and manifest.json, SHA-256 `49d243307d131f68968cfae0475efd04abf1b735cfcb6d62d56b7cb8a7851a9b`. It includes the exact group/view identities and source images, four verified training caches, teacher features and logits, 52 full student states, 104 held-out prediction vectors, fitted loss histories, integrity failures, replay, costs and cold/marginal build information. The audit verifies source pixel and label identities using only the official-training raw files, pair reuse counts and the stored predictions.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$role = 'workstreams/quantum_extensions/ext006'
$target = 'artifacts/EXT-006-R1-independent-replay'
& $py -B -X utf8 "$role/run.py" prepare --out $target
& $py -B -X utf8 "$role/run.py" train --out $target
& $py -B -X utf8 "$role/run.py" analyze --out $target
& $py -B -X utf8 "$role/lifecycle.py" $target
& $py -B -X utf8 "$role/audit.py" $target 'C:\Users\Ryaan\Desktop\qrkd'
```

The original immutable experimental code is `d95a7d1f410c26de126cedbbc45b6987462746d1`; report/lifecycle and accession record any later commits. Timings vary on this shared host. Raw features are already present for the online comparator, and the comparison includes a separate fresh-CNN cost probe. A domain test with an unrelated corpus or different teacher model family would extend the registered scope.
