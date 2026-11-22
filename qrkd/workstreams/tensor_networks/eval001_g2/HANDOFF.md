# EVAL-001 G2 replay

Use the role execution source adbd147b89ec433b0351a2b1bbbd1e30e012f041 and the score-free fixture 6e03657d7cc8b661bde4238c22cc95b6aad240ad. The auxiliary archival and NumPy check sources were added in b345c3ea7250f7d3261b5dbc9bb8e3b11287aa63. The original public FP64 adapter is unchanged. FP32 uses the historical sensitivity executable from Git object 0144118ac6b8171a4f7477e946729df6423230d4. The current public adapter explicitly rejects a packed FP32 call in the same environment.

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
$check = 'C:/ProgramData/Anaconda3/python.exe'
$canon = 'C:/Users/Ryaan/Desktop/qrkd'
$raw = 'artifacts/EVAL-001-G2-replay'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:RAYON_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
New-Item -ItemType Directory -Path $raw
& $py -s -B -X utf8 workstreams/tensor_networks/eval001_g2/select_fixture.py $canon "$raw/fixture.replay.json"
Get-FileHash "$raw/fixture.replay.json" -Algorithm SHA256
& $py -s -B -X utf8 workstreams/tensor_networks/eval001_g2/run.py $canon $raw fp64
& $py -s -B -X utf8 workstreams/tensor_networks/eval001_g2/run.py $canon $raw fp32
& $py -s -B -X utf8 workstreams/tensor_networks/eval001_g2/capture_auxiliary.py $canon $raw
& $check -s -B -X utf8 workstreams/tensor_networks/eval001_g2/check_raw.py $raw "$raw/independent-replay.json"
```

The recomputed fixture must hash to 8514bab8c931e081ff3419385e34e4eb24b0f38e454fbc4ea6d6a526e1d7934c. Training and development targets are disjoint and grouped by their corrected source components, with 54 and 39 shifts respectively. The report gives score tolerances and numerators. Timings, process IDs and absolute paths vary by run.

Each dtype subdirectory contains the exact inputs, complete query-by-key allowed matrix, segment positions, source context for each prediction, NLL trace, per-position worst logit error, all full-vocabulary packed/segmented arrays and positive/negative perturbation checks. Auxiliary arrays are lossless bitwise XOR deltas from the associated stored base tensor, indexed in auxiliary/{fp32,fp64}/inventory.json. To reconstruct, view the base as uint32 (fp32) or uint64 (fp64), XOR its elements with xor.npy, and reinterpret the original floating dtype. The score manifest binds every raw artifact and every reconstructed auxiliary tensor is SHA-256 checked during retention.

One score-free preflight referred to a nonexistent WikiText retained-record alias. The corrected selector reads the already committed custody manifest at research/evidence/custody/v2/wikitext2/manifest.json. The failed preflight had no model or performance measurements. The rule, source data and threshold stayed fixed across that correction.
