# Frozen teacher-cache costs for the four WikiText-2 Milestone 1 fits

22 November 2026 · EFF-LM-01-CACHE · Exact training-tape accounting and conditional resource estimate

The four signed GTX 1650 Max-Q fits made **2,032 teacher transformer forwards on 948 distinct physical inputs**. Capturing on first use could replace 1,084 subsequent forwards. An FP16 cache of the complete final hidden state would write **186.38 MB** and peak at **99.88 MB** if each input were released after its last consumer. The native GTX run used a live teacher. Its journals do not measure the end-to-end time of a cached update. [Exact measurements, projections and SHA-256 inputs](result.json)

## What the four fits share

Both methods in each seed used 127 logical updates at four windows per update. The actual execution used a physical microbatch of one, stride 64, context 128 and a full-vocabulary head tile of eight owned predictors. Every selected window had 128 tokens. There was no physical right padding in this panel. Re-collating four windows into a different physical forward would leave the signed numerical regime. The two arms used identical training schedules, a frozen FP16 GPT-2 width-768 teacher, a 50,257-token vocabulary, KD weight 0.5 and temperature 2. The trig arm additionally used the final normalized hidden states at the registered first-row anchors with relation coefficient 0.025. [Source and verification hashes](result.json)

| Seed | Physical windows per arm | Transformer positions per arm | Owned predictors per arm | R1 anchor / pair occurrences in trig arm |
|---:|---:|---:|---:|---:|
| 104729 | 508 | 65,024 | 32,812 | 508 / 508 |
| 104759 | 508 | 65,024 | 32,805 | 506 / 506 |

The training-only replay verified both schedule digests, every per-update owned count and both ordered relation tapes against the signed receipts. Sixty-eight source windows appeared in both seeds. Thus 880 keys had two uses and 68 keys had four, averaging 2.143 uses per key. Distinct keys cover 121,344 context positions and 61,231 owned predictors. Across the four fits there are 260,096 context position occurrences and 131,234 owned predictors. Overlapping tokens in different contexts remain separate keys. The scanner used the pinned tokenizer and physical released training file. It used no validation or test payload, model execution, or CUDA. [Train-only reconstruction](account.py)

The exact key binds the teacher checkpoint, tensor state, eval mode, input file, tokenizer, physical row identity, complete ordered token IDs, absolute document offsets, physical shape, attention and ownership masks, relative position IDs and the numerical software/device policy. Within one immutable namespace the length and offsets determine these masks and positions. The source/ownership key in the calculation retains the full token-window digest. A different student or arm alone preserves the teacher representation. A different context, position or batching policy, teacher state or backend requires another key. Bind the head, tile shape, precision and vocabulary for stored logits, and the source tap, normalization, scale, anchors, pair order and distance formula for stored relation values.

## Payload and I/O

Values below are conditional on a native FP16 payload. The order is KD and then trig for seed 104729, followed by the same two methods for seed 104759. The first use both computes the teacher target for its consumer and writes one immutable entry. Each later use reads it. The high-water mark releases an entry immediately after its last use; persistent retention equals the unique payload. Headers, file alignment, residency, checkpoint storage, host/device copies and concurrent workers are additional. Decimal MB/GB are used. [Byte-exact FP16 and FP32 counts](result.json)

| Target | Unique bytes written | Peak live bytes | Subsequent bytes read | Reads with all entries built ahead |
|---|---:|---:|---:|---:|
| All final hidden rows, width 768 | 186.38 MB | 99.88 MB | 213.12 MB | 399.51 MB |
| Owned predictor hidden rows, width 768 | 94.05 MB | 50.40 MB | 107.52 MB | 201.58 MB |
| Full logits at each owned predictor, width 50,257 | 6.155 GB | 3.298 GB | 7.036 GB | 13.191 GB |

The observed four endpoint checkpoints were 364,171,551 bytes each, 1,456,686,204 bytes together. Those files are additional to the cache. An atomic replacement can transiently need another checkpoint-sized file. The signed producer archive lists 1,458,041,706 bytes across all 42 indexed files before any proposed cache. FP32 doubles the cache payload values in the table. Each hidden option still runs the teacher LM head on the exact owned predictors and retains the student backward pass. The cropped option covers every registered trig anchor, which the source selects from owned predictor offsets. Its compact reader must preserve offset order, selected head tiles and the same tensor values. The prior CPU study validated the complete final hidden path only. Native FP16 capture on this GPU, the cropped adapter, and replay of cached logits still require device-specific parity checks.

A logits cache can also bypass teacher LM-head execution. For the trig arm it additionally needs the registered teacher relations or their source features. Storing a native FP32 scalar per ordered teacher pair costs **4,056 bytes** for 1,014 occurrences across the two trig tapes, including repeated edges. This sidecar binds each scalar to its first-row endpoints. A pooled vector or pair-only cache cannot supply exact token-wise, 50,257-class KD. An average or top-k teacher target would change the objective. Saving four pre-summed angles per anchor can reorder floating-point subtraction and summation relative to the native pair calculation. Full student LM-head, KD and relation gradient paths remain live in every exact candidate.

## Where caching breaks even

For build-ahead, let **C** be cold capture, serialization, validation and write time, and let **Lᵢ−Wᵢ** be the measured difference for consumer *i* between its complete live update and its warm cached update. Break-even requires **Σᵢ(Lᵢ−Wᵢ) ≥ C**. The warm cost includes lookup, identity verification, read, host/device transfer and remaining teacher head and student work. With common savings Δ>0, the first break-even count is ceil(C/Δ). With capture on the first live visit, the corresponding test compares savings on the 1,084 hits against all additional costs on the 948 first visits. Constructing ahead additionally reads the first consumers' entries; its reads appear separately in the table.

Under an illustrative sustained **500 MB/s** aggregate storage rate, first-use writes plus hit reads take at least **0.80 s** for full hidden, **0.40 s** for cropped hidden and **26.38 s** for logits. The required average saving per avoided live call just to pay for that traffic is **0.74, 0.37 and 24.34 ms**, respectively. These are bandwidth calculations with sequentialized I/O. Small-file latency, hashes, serialization, compression choices and PCIe transfers can dominate. Host RAM or GPU residency would change the I/O and memory ledger. The maximum count reduction is 53.35% of teacher transformer calls. Translating it into a fraction of full-update time requires component timings.

The original producer measured two CPU FP32 B4 train-only batches with lengths at most 31 and 27. Their serialized cache occupied 713,182 bytes. Cache-specific cold construction took 7.665 s; median file read and verified service were 1.11 ms and 86.70 ms, respectively. The independent review reproduced hidden tensors, full-vocabulary tiles, student gradients and Adam updates. Mean two-batch cold break-even was four uses for ordinary KD and 96 for full R2. Individual observed passes implied 3 or 6 uses for KD, and no finite break-even or 35 uses for R2. The R2 timing changed sign. The original serialized FP32 data changed on conversion to FP16. Neither CPU method/timing establishes a GTX threshold for this two-arm M1 dose or for native R1. The old 165-fit cache census has a different physical execution, corpus coverage and queue. Its totals are inapplicable here. [Reviewed CPU timing carried into this ledger](result.json)

## Optional longer dose on the measured device

The last synchronized progress entry of each actual M1 fit covers job-local initialization, training and eight checkpoint writes, ending before development evaluation. The clocks below exclude shared preparation and scoring. [Verified progress SHA-256 and native journal scope](result.json)

| Seed | Arm | 127-update fit clock | Owned targets/s |
|---:|---|---:|---:|
| 104729 | KD | 288.26 s | 113.83 |
| 104729 | trig R1 | 266.56 s | 123.10 |
| 104759 | KD | 279.81 s | 117.24 |
| 104759 | trig R1 | 344.59 s | 95.20 |

The four fit clocks total **1,179.21 s** at **111.29 owned targets/s**. A separately specified additional 127 updates per arm would add 508 updates. At the observed traffic and checkpoint cadence, budget **about 19.65 minutes of fit wall** on the same shared GTX, plus resume/setup, serialization and any separately scheduled scoring. This point estimate assumes a similar mix of owned targets, windows and machine load. For comparison the measured M1 invocation took 1,366.59 s all-in, leaving 187.38 s outside these fit clocks. A new 254-update-per-arm run from scratch projects about 39.31 fit minutes before other costs.

If a longer-dose comparison is commissioned, freeze the ordered next-window segment and both methods' stopping rule first. Continue from each of the four sealed checkpoints and restore the student's weights, AdamW moments and step count, AMP scaler, exact consumed-token/schedule cursor and transform state. The registered native code has constant learning rate, zero student dropout and no learning-rate scheduler. A recipe with a scheduler must preserve its state and global step; stochastic changes additionally need their RNG state. The original runner verifies the 127-update manifest, so a separately identified suffix and verified prefix-continuation adapter are necessary. This costing supplies no learnability or speed result at the longer dose.

## Reproduce

From the assigned repository worktree, use the project interpreter with its existing tokenizers dependency. The command uses the archived training payload, tokenizer and four signed training-progress journals, and Git objects for the registered native code and independent reviews. It writes a JSON ledger containing counts and costs only. [Implementation](account.py)

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$p = 'workstreams/quantum_extensions/language_efficiency_cost'
& $py -B -X utf8 "$p/account.py" --canonical C:/Users/Ryaan/Desktop/qrkd --out "$p/result.json"
```
