# Independent frozen-teacher cache review • 2026-11-22 UTC

The two real WikiText CPU batches reproduce the archived GPT-2 final hidden tensors exactly. A conservative deployment guard also matters in practice. The review process produced its own cache keys because its PyTorch build-report digest differed. The source teacher, loaded parameters and buffers, model config, token and mask identities, PyTorch version, processor label, thread count and deterministic settings matched. The original author retained only the digest of `torch.__config__.show()`, so the differing build-report line and cause cannot be identified. The verification created a fresh capture under the current binding and compared its decoded tensor directly with the original. [Bound results](../language_cache_review/results.json) · [Rerun and guards](../language_cache_review/parity.py)

The paired test uses two B4 training-only batches with largest lengths 31 and 27, a frozen 12-layer width-768 FP32 teacher and two six-layer width-384 trainable students. Their sequence was A, B, A, B for ordinary KD and for full R2 with distance and angle terms. Sixteen real cached/live optimizer updates were compared with the original receipts. Each update reproduced all 76 student gradients and post-step parameter tensors, all Adam first and second moments and step counters, the full objective record, and each occupied 50,257-way teacher head tile. The teacher received no gradients. The review’s independent decoder checked the payload checksum and expected shape on each reload. Changed ownership, shape, mode, parameter state, corrupted data and conflicting writes were exercised; the retained inputs and model never scored an official or development example. [Execution and source scope](../language_cache_review/HANDOFF.md)

| Original two-batch passage | Ordinary KD | Full R2 |
|---|---:|---:|
| Live minus cached wall time on each of two passes, seconds | +2.799, +1.525 | −0.059, +0.219 |
| Sample SD of paired time saved, seconds | 0.901 | 0.197 |
| Cold break-even at mean saving, uses | 4 | 96 |
| Break-even derived separately from the two passes | 3, 6 | No finite break-even, 35 |

The common cold charge specific to the cache was about 7.67 seconds. The R2 time difference changes sign between passes and has only two paired observations. At ten reuse passes the KD projection is 102.12 seconds with cache versus 116.08 live; the full-R2 projection is 107.51 versus 100.65. The repeats share a machine and OS page cache, and cannot estimate the steady-state device time or variance for full B4×512 source training. [Timing receipts](../language_cache_review/receipts.py)

| Original REP-002 order | FP16 payload high water | FP16 cache plus checkpoint envelope |
|---|---:|---:|
| Retain every distinct ordered batch forever | 327.46 GB | — |
| Release each batch immediately after its last registered use | 72.23 GB | 129.07 GB |
| Retain WikiText per seed and stream PTB/IMDb | 10.15 GB | 69.68 GB |

An independent interval sweep reconstructed all 15 registered tape digests and 165 ordered jobs. The 150 teacher-using fits make 2,700,950 batch visits with 261,131 distinct exact ordered batch keys covering 213,188,641 padded positions. The entries bind corpus, ordered windows, owned offsets, physical shape and right padding. Each FP16 position of width 768 costs 1,536 bytes, and FP32 doubles that. The global cache can share each key until its last original-order consumer. The simultaneous footprint with checkpoint retention peaks in a different job from the cache alone. Each job reserves every prior endpoint plus one current checkpoint and its temporary atomic replacement at 364,170,975 bytes per checkpoint. This is a within-job envelope, not a measured disk trace. Filesystem overhead, the 1.95 GB journal scenario, transfer and other writers are additional. The observed producer free disk was about 112.10 GB. [Independent schedule reconstruction](../language_cache_review/storage.py)

The archived blocks are genuine CPU FP32. Converting their 178,176 elements to FP16 and back changes 178,135; the maximum absolute change is 0.10715. The FP16 table therefore describes a prospective native-precision storage budget. Real CUDA precision parity, transfer, working-set contention, sustained I/O and model-quality effects require separate evidence. The independent storage verifier initially overflowed the checkpoint budget using Windows default 32-bit arithmetic. The retained failing calculation was corrected to explicit 64-bit bytes, checked against the analytic final checkpoint reservation and rerun. This review adds engineering evidence within the existing COST-001 and E05 scopes.
