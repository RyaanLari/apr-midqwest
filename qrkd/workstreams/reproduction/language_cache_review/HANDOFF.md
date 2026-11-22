# Frozen public teacher cache supplement

The independent review is confined to the source-matched WikiText CPU engineering test and a nonmutating schedule calculation. The operational REP-002 recipe continues to use its preregistered source trainer. The existing COST-001 and E05 scientific scopes stand. [Producer report](../../quantum_extensions/reports/COST-001_language_teacher_cache.md) · [Independent review protocol](PROTOCOL.md)

From a role worktree containing all source inputs and the project environment, use a fresh output directory and the frozen canonical train-only source packets. The original source-role checkout is used only to authenticate its raw accession bytes, including mixed line endings. The review stores new-key caches separately and compares decoded tensor payloads with the original. The complete schedule replay uses the original role’s `artifacts/rep002-p1-prep-20261122` physical row/alias census. Each process uses CPU0 and one thread.

```powershell
$raw = 'artifacts/language-cache-review-r1-20261122'
$p = 'workstreams/reproduction/language_cache_review'
$canonical = 'C:/Users/Ryaan/Desktop/qrkd'
$python = "$canonical/.venv/Scripts/python.exe"
& $python -s -B "$p/parity.py" --out $raw --canonical $canonical
& $python -s -B "$p/storage.py" --census artifacts/rep002-p1-prep-20261122 --output "$raw/storage-checked.json"
& $python -s -B "$p/receipts.py" --worker 'C:/Users/Ryaan/.codex/worktrees/qrkd-quantum-extensions/qrkd' --output "$raw/receipts.json"
& $python -s -B "$p/finish.py" $raw
```

Run the corruption test on a newly created output tree. The negative fixture deliberately leaves a corrupted duplicate in its own `guards` directory. The original source artifacts and newly captured valid payloads remain separately addressable. Use the original and current binding diagnostic to distinguish a legitimate cross-environment miss from an invalid silent cache hit. [Review measurements](results.json)
