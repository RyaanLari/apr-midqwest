# Replaying the transfer-custody audit

Run these commands in a clean checkout containing the release implementation. Use an empty raw directory, a separate derived output directory, and the canonical *training/development only* source tree. The raw output contains no passages or token-ID arrays. The portable W2 mask and six-excerpt trace retain stable identifiers and intervals. The producer native ID is 01a20188-ec3f-7161-b572-9759c91b1095. The primary scanner ran from clean 10b4c4e7de1763e71fe2e307854dd0867936abe9 after prospective freeze c47df6c. The direct byte algorithm was frozen at c6728dc before its run. All computation uses one CPU affinity and local tokenizer bytes.

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
$canon = 'C:/Users/Ryaan/Desktop/qrkd'
$src = 'workstreams/tensor_networks/transfer_overlap'
$raw = 'artifacts/transfer-overlap-independent-raw'
$out = 'artifacts/transfer-overlap-independent-derived'
New-Item -ItemType Directory -Path $out
& $py -s -B -X utf8 "$src/audit.py" $canon $raw
& $py -s -B -X utf8 "$src/verify_bytes.py" $canon $raw "$raw/independent-bytes.json"
& $py -s -B -X utf8 "$src/target_union.py" $raw "$out/target_union.csv"
& $py -s -B -X utf8 "$src/maximal.py" $raw "$raw/maximal.json"
& $py -s -B -X utf8 "$src/export_coordinates.py" $canon $raw $out
& $py -s -B -X utf8 "$src/package.py" $raw $out
```

The closed producer archive is artifacts/transfer-overlap-t1-20261122. The two run receipts include real timestamps, PID, peak working set and durations. Independent timings and their file hashes will differ. Match scientific tables, ledger coordinates and source digests after checking the retained inventory. In the portable W2 mask, “owned_ranges” holds predictable interior target indices. “completion_ranges” requires L−1 immediately preceding matched tokens. Both are zero-based, left-inclusive and right-exclusive. A cell is qualified by the donor roster (p1_fit or full_fit) and window length (32 or 64).

The pinned GPT-2 tokenizer.json SHA-256 is 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6. Full input references are the W2 manifest a0ad55e1421ea0d4a97c2b978db9227730c0874d5e63e261dc9ae4db428873e6, the PTB/IMDb full release manifest 3ffe695a7abc24def119ed696716ca4b20a843407cda443fac6e8154148373b1, and the registered REP-002 train/dev census 15e2a2c15187e8ff1f137a0af53a05b8877901aec551e6cb76e0af6391bccde0. [Canonical REP inventory](../../../research/evidence/retained/rep002-p1-prep-20261122.json) · [Earlier whole-document comparison](../../../research/evidence/custody/v1/language/cross-corpus-content.json) · [Source and authorization hashes](observed.json)
