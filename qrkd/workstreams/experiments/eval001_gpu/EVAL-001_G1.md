# EVAL-001 G1 — Local GPT-2 gradient and resource preflight

On 2026-11-21 America/Chicago (2026-11-22 UTC), a frozen public GPT-2 teacher and a randomly initialized six-layer student passed train-only gradient checks. A direct batch-4, length-512 step exhausted the configured CUDA allocation. Token-tiling the full vocabulary projection and recomputing it in backward preserved physical batch 4 and completed two AdamW steps. This is a calibration before TRAIN-001 and later REP-002.

## Setup and gradient checks

The [frozen protocol](protocol.json) uses public `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, with 124,439,808 frozen parameters. The student has 30,339,456 parameters, six layers, six heads and width 384. Each input row is a prefix from a different pinned WikiText-2 training document. Row boundaries are kept separate, and each row’s first token is context only. The relation uses four semantic offsets on the first row, a repeated ordered pair, SPEC-001 token-bin means and the revised REF-001 four-wire R2 fidelity. The loss weights, temperature and mean Huber reduction are explicit in the protocol. The probe uses teacher float16, student float32 parameters, float16 CUDA autocast and float32 reductions.

In the 24-token check there were 23 valid targets. Our shifted CE mean was `10.739712259` versus `10.739712715` from the model’s API. Temperature-2 KD mean was `6.897066863` under both formulations. On the last student MLP projection, standalone gradient norms were 5.33559 (relation), 5.35002 (CE) and 1.53258 (KD). The detached relation scalar still required grad and produced no student gradient. An isolated relation-only SGD step moved the witness by norm 0.00533559, then restored its starting value. The frozen teacher had no gradients and no parameter-version changes across the completed run.

## GPU measurements

The corrected run used a GTX 1650 Max-Q 4 GiB with driver 546.29, Torch 2.7.1+cu118 and Transformers 4.51.3. PyTorch’s per-process allocator was capped at 90% to leave desktop reserve. One full-vocabulary FP32 matrix with 2,044 target rows occupies about 392 MiB. The direct path’s request for a matrix of that size failed with 3.52 GiB already allocated under the 3.60 GiB cap.

| Scenario | Outcome | Synchronized seconds | Peak Torch allocated (bytes) | Peak Torch reserved (bytes) | Valid targets/s |
| --- | --- | ---: | ---: | ---: | ---: |
| full_logits cold | out_of_memory | 1.888 | 3,776,523,264 | 3,804,233,728 | — |
| checkpointed_head cold | succeeded | 3.476 | 1,182,390,272 | 1,566,572,544 | 588.0 |
| checkpointed_head steady | succeeded | 3.456 | 1,429,706,752 | 1,577,058,304 | 591.5 |

The tiled strategy evaluates all 50,257 vocabulary logits for each target. It keeps at most 128 target rows’ softmax graphs live per tile and recomputes them for backward. The teacher, student, four relations, valid-token denominator and physical batch were the same declared workload. No fallback to physical microbatch 1 was needed. NVIDIA SMI sampled the whole GPU every 500 ms and observed seven in-window steady samples, median 100% utilization and peak 1,584 MiB board memory in that window. The first attempt measured 580.2 targets/s steady and the corrected attempt 591.5. These two observations measure on-device steps with preloaded tokens and include forward, backward, optimizer and synchronization.

## Conditional reproduction cost

The [train-only counter](count_tokens.py) read all three prepared train splits, verified their hashes, normalized and exactly deduplicated documents, used the pinned GPT-2 tokenizer with no BOS/EOS, and excluded each document’s first token from the count.

| Corpus | Valid targets per epoch | Three epochs at 591.5 targets/s (hours) |
| --- | ---: | ---: |
| WikiText-2 | 2,392,386 | 3.37 |
| Penn Treebank | 1,076,401 | 1.52 |
| IMDb | 6,721,635 | 9.47 |
| Total | 10,190,422 | 14.36 |

At this measured rate, IMDb alone exceeds the registered 480-minute REP-002 allocation for a single method and seed. WikiText-2 and PTB fit the nominal arithmetic individually. All three total 14.36 hours for one method and seed. These are conditional estimates extrapolated from two short steps on full WikiText-2 rows. Real runs also need a frozen packing or padding schedule, data loading, evaluation, extra losses where specified, and repeated methods/seeds. Short PTB rows in particular can reduce throughput without verified document-isolated packing. The source does not report its own scoring denominator or complete packing procedure.

## Artifact and replay status

The first process (PID 4408, commit `b864bf33614cb089d43f3b51af0db9866a9694f8`) passed the gradient and device stages but exited 1 while serializing its final receipt because it lacked a `platform` import. The provisional success status describes the stages only. The raw folder and exact exit record are preserved. The corrected process (PID 2964, commit `9660a41cac2d20f52644ad9b5f25bb76dd68e963`) exited 0 with a complete manifest and repeats the same memory and gradient observations. The separate token-count process exited 0. No GPU or CPU jobs remain active.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 workstreams/experiments/eval001_gpu/probe.py --model C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model --language C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-language-sources-20261122T045645Z --output artifacts/eval-001-g1-review-replay
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 workstreams/experiments/eval001_gpu/count_tokens.py --model C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model --language C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-language-sources-20261122T045645Z --output artifacts/eval-001-g1-review-replay/token-counts.json
```

See the [evidence index](evidence.json) and [corrected raw manifest](../../../artifacts/eval-001-g1-gpt2-replay/manifest.json). No development or final holdout was accessed, and A02/A04 task disposition rests with the coordinator and independent reviewer.
