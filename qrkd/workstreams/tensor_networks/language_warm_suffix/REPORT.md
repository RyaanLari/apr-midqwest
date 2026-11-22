# Warm sparse R1 suffix fitting witness

The continuation comprises 127 logical B4 updates on 508 physical fitting windows in 13 published training articles. It owns 32,779 distinct prospective next-token targets after the original 32,976. The complete 254-update tape owns 65,755. Of 127 first-window semantic plans, 126 contain four directed pair occurrences and one contains zero. **Step 164 has a single eligible predictor** at local offset 126 of `wikitext2:train:row14803`, window [2753,2881), and owns only absolute target 2880 in that first B1. The sparse branch receives its ordinary objective across the B4 at this update. No different physical window supplies a substitute relation. [Every B4 and semantic-plan fingerprint](full-suffix.json)

| Quantity | Value |
|---|---:|
| Relation pair occurrences, including repeated 01 | 504 |
| Distinct directed pairs, scoped to each update | 378 |
| Predictor endpoint presentations, with multiplicity | 1,008 |
| Distinct participating predictor coordinates | 504 |
| Ordered 127-batch native tape SHA-256 | `cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b` |
| Complete 254-batch native tape SHA-256 | `686e742c076dc2e83a90c3bf9f7d757372d88f03c0fd40a6dcbc51995e12b23f` |
| Ordered sparse pair stream SHA-256 | `f787fc989184e31c623af3de5492b11f42aabbcc8352776438e320f3fd1f0279` |
| Full-suffix witness file SHA-256 | `19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458` |

`full-suffix.json` at commit `090a4b3b51a7890a606375bcce0f3984be5d40ef` contains the 127 row records expected by the training owner. Each record includes absolute `step`, `owned_targets`, native `batch_sha256`, `pair_occurrences` and `relation_sha256`. The latter hashes only the native `keys`, `pairs` and `triples` plan. In the λ0 branch the native updater skips the relation entirely. In the λ4 branch the semantic plan still exists at the empty update and its raw-loss dictionary is empty. A separate check against the actual native semantic extractor on zero-valued hidden tensors reproduced all 127 identity hashes, including that empty case. It never loaded a GPT-2 actor. [Verifier and exact controls](check.py) · [Measured checks](checks.json)

Call `verify_initial_state(checkpoint_path, student, optimizer, scaler, cpu_rng, cuda_rng)` from `restore.py` immediately after separately restoring each branch and before that branch’s first immutable suffix update. Pass the actual current CPU/CUDA generator state tensors. Require both returned `restore_sha256` values and all component identifiers to match. The receipt covers the known historical archive bytes, live native model digest, bound ordered optimizer parameter objects, all moments and counters, param-group hyperparameters, enabled AMP scaler and both initialized generators. All 76 counters must equal 127. The immutable predecessor checkpoint has SHA-256 `d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614`. A disposable synthetic reference compared two independent restores and rejected ten altered state or ordering cases. Actual GPU branch start receipts remain the training owner’s responsibility. The helper copies state in small chunks for hashing and does not change its values, use a model forward, step an optimizer or draw random numbers. [Branch-state attestation](restore.py)

Reproduce with the frozen native checkout and fit release. The local checks used CPU6 with one thread and no initialized CUDA device. The sole-GPU training owner received the tape and actor attestation interface. No suffix fitting or development evaluation occurred under this task.

```text
python -s -B -X utf8 tape.py --native-root NATIVE --input-root PUBLIC_INPUT --output replay.json --cpu 6
python -s -B -X utf8 check.py --native-root NATIVE --input-root PUBLIC_INPUT --output checks-replay.json --cpu 6
```
