# IMDb source-group audit handoff

Use the reproduction worktree for all relative paths. The CPU producer used Python 3.11.11 with PyArrow 24.0.0 in the previously verified corpus interpreter, one logical CPU and one thread; no packages were installed. The source archive was obtained by HTTPS using curl from Stanford on 2026-11-22 UTC, status 200, 84,125,825 bytes, 13.302390 seconds. SHA-256 c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe. The archive was retained unmodified.

```powershell
$py = 'C:\Users\Ryaan\.conda\envs\ece313\python.exe'
$raw = 'artifacts/proto001-imdb-movie-groups-v2'
$base = 'C:/Users/Ryaan/Desktop/qrkd/artifacts'
$train = "$base/spec002-language-sources-20261122T045645Z/raw/imdb-train.parquet"
$protected = "$base/proto001-group-ledger-v1/official-text-sources-a2/imdb-test.parquet"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = 'src'
& $py -B -X utf8 -m workstreams.reproduction.imdb_group_audit.audit "$raw/aclImdb_v1.tar.gz" $train $protected "$raw/fresh-replay"
& $py -B -X utf8 -m workstreams.reproduction.imdb_group_audit.check_packet "$raw/fresh-replay" "$raw/fresh-check.json"
```

The raw manifest's code ID and timestamp identify each particular replay. Matching source revisions yield stable ordered maps, JSONL files and selected identities. The first attempt used the project PyTorch environment, which lacked PyArrow. The second used Anaconda base's PyArrow 11 build, which was incompatible with its effective NumPy 2.4.4 in the external execution context. Both failed at the initial TRAIN Parquet import after original archive parsing and before any output or official Parquet projection. An import precheck in the previously proven corpus runtime passed and the unchanged commit completed both joins.

The coordinator owns canonical identity-ledger integration. Transfer only the reviewed identity files and manifest to the tracked custody registry and keep the training/dev document packet in the ignored store. A new eligible experiment must bind the new movie-group packet and its selected IDs. The independent reviewer has the raw archive and evidence for verification. The older v1 source and selection remain available for historical audit. A separate WikiText audit and the active REP vision GPU queue belong to their respective owners.
