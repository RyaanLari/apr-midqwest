# Frozen GPT-2 teacher cache on real WikiText training windows

November 22, 2026 UTC. A serialized final-hidden cache preserved every checked student gradient and Adam update on two short CPU batches. Complete-update timing showed a saving for ordinary KD in this sample and a difference below one percent for the full R2 method. Keeping every distinct exact batch until queue completion exceeds available storage. Last-use release reduces the FP16 cache peak to 72.23 GB before checkpoint retention. The operational source run continues on its registered path. [Protocol](../language_teacher_cache/PROTOCOL.md) · [Measured results and projections](../language_teacher_cache/summary.json)

## Paired CPU execution

The source and tokenizer pins, eight exact document IDs, row spans, position/attention/ownership mask hashes and input hashes were frozen at `74ecf5d` before any model execution. WikiText came exclusively from the public training partition. Each physical batch contained four distinct document prefixes with different right padding. The longest sequences were 31 and 27. The third row of each batch included additional context-only tokens. A frozen public GPT-2 teacher (12 layers, 768-wide) produced its FP32 final normalized hidden representation. The standalone helper wrote each tensor to a distinct, verified file using atomic publication and read it back for every cache update. The first block occupied 381,167 bytes and the second 332,015 bytes, for 713,182 serialized bytes total. No full teacher logits were stored. [Frozen source identities](../language_teacher_cache/identities.json) · [Cache implementation](../language_teacher_cache/cache.py)

Each route called the source `language_training.train_step` with an ordinary six-layer, 384-wide student, the real tied 50,257-class teacher output head, a full exact vocabulary KD objective and AdamW. The ordinary-KD student used seed 872101 and the full-R2 student used 872113 with registered distance, angle and QRKD terms. Training dropout stayed active. Fresh paired routes replayed each starting state, all RNG streams, masks, examples and the order A,B,A,B. Across all eight paired update comparisons, the SHA-256 digests matched for every occupied full-vocabulary teacher logit tile, final teacher tensors, direct registered quantum and RKD teacher target checks, executed CE/KD/relational-output record, every one of the 76 student gradient tensors, all weights and all Adam first/second moments and step counters. Every checked student gradient was finite, the overall gradient was nonzero and the teacher received no gradients. No held-out predictions or model-quality scores were collected. [Paired CPU trace](../language_teacher_cache/run-01/result.json) · [Benchmark source](../language_teacher_cache/bench.py)

| One pass over both batches | Ordinary KD | Full R2, distance and angle |
|---|---:|---:|
| Mean live-teacher full-update seconds | 11.61 | 10.06 |
| Mean cached-teacher full-update seconds | 9.45 | 9.98 |
| Warm speed ratio, live divided by cached | 1.229 | 1.008 |
| Cold-inclusive break-even uses at those means | 4 | 96 |
| Projected 10-use live / cold-inclusive cached seconds | 116.08 / 102.12 | 100.65 / 107.51 |

The exclusive cold cost was 7.67 seconds, covering a measured 4.51 s full in-memory teacher state binding, request construction, both teacher captures and durable cache writes. The two forwards cost 1.52 and 1.56 s. File writes including flush took 11.5 and 8.8 ms. Both routes shared the 7.32 s source verification and 1.92 s teacher load. Across eight actual update-time reloads, median file-read time was 1.11 ms; key checks, disk reads, hashing, deserialization and copying together took 86.70 ms median. First verification reads took 31.2 and 43.5 ms of file-read time immediately after writing. The OS controlled its page cache, so these reads do not estimate sustained physical storage throughput for hundreds of GB. Peak measured process working set was 1.76 GB. Only two paired two-batch passes per condition were timed, in opposite route orders across conditions. Even the sign of the full-R2 time difference changed between its two passes. Its 96-use threshold is unstable. Student checkpoints, optimizer state and logits remained out of the disk cache. [Per-pass timing and named reuse counts](../language_teacher_cache/summary.json)

The cache address binds ordered physical rows/token values, right-padding shape, pad ID, both masks, positions, dtype, frozen model revision, full loaded parameter/buffer hashes, model configuration, implementation and CPU software/runtime state. Checked semantic changes deny reuse. A reader checks payload size, dtype, shape and digest before exposing it. The cache supports frozen FP32 CPU execution; it requires a fresh binding after an out-of-band weight write and checks ordinary in-place changes at every lookup. An independent fresh binding after a changed parameter gives a different full-state hash. Retain the source artifact, full context manifest, code and process discipline when using this optional helper. [Valid request and corruption controls](../language_teacher_cache/guards.json) · [Guard implementation](../language_teacher_cache/validate_cache.py)

## Storage over actual source schedules

The producer census supplied representative document IDs and lengths for WikiText-2, PTB and IMDb. A separate schedule implementation reconstructed every window, end-aligned overlap, active target start and padded microbatch, including batches spanning epoch boundaries. All 15 registered order hashes matched across five named seeds and three shuffled epochs. A key repeats only when the same corpus, ordered endpoints and owned positions repeat at the same physical shape. Ten of eleven methods use the frozen teacher on the same schedule. The remaining method is task-only. Together the 165 fits have 2,971,045 logical updates and 1,681,614,660 owned target occurrences. The 150 teacher-using fits account for 1,528,740,600 owned targets and 2,315,469,130 padded physical position occurrences before reuse. [Per-corpus, per-seed schedule counts](../language_teacher_cache/corpus_sizes.json) · [Schedule reconstruction](../language_teacher_cache/size.py)

| Corpus | Exact batch keys across all five seeds, FP16 GB | Fixed seed, three epochs, FP16 GB | Hypothetical unpadded unique row, FP16 GB |
|---|---:|---:|---:|
| WikiText-2 | 30.71 | 9.96–10.14 | 3.91 |
| PTB | 38.76 | 7.75–7.76 | 1.72 |
| IMDb | 257.99 | 51.59–51.68 | 11.94 |
| All corpora | 327.46 | Per-corpus runs shown above | 17.57 |

The full panel needs **261,131 distinct exact-batch keys** covering 213,188,641 physical positions. Payload alone is 654.92 GB FP32, or 327.46 GB for a genuinely FP16 teacher producing a device-validated FP16 cache. Both exceed the campaign's observed approximately 120 GB filesystem allowance. The live census saw 113.85 GB free. A bounded cache for one fixed seed and corpus could fit at the indicated sizes before metadata, scratch, checkpoints and competing writes. Such a policy forfeits cross-seed sharing, and its device-specific speed must be measured at the actual context length. No corpus-scale tensor archive was built. File headers, directory allocation and I/O would raise physical storage. A hypothetical independently evaluated unpadded window cache needs only 72,024 distinct rows, 11,438,386 physical positions and 35.14 GB FP32 or 17.57 GB FP16. This architectural change removes other batches' padding and row composition from the identity. Exact parity for the separately computed condensed row representation remains unmeasured. [Aggregate storage arithmetic](../language_teacher_cache/summary.json)

## Cache lifetime in the registered order

All 165 job identities and all 15 window tapes were replayed using the original seed → method → corpus order. A job that needs the teacher visits the same ordered batch keys each time its seed and corpus recur. The complete queue contains 2,700,950 such visits. Keeping all 261,131 keys until the end would consume 327.46 GB FP16. Capturing each key on its first use and releasing it immediately after its **last registered user** peaks at only **72.23 GB**. That is a payload forecast from actual tape identities and lengths; it does not require changing any job order. [Queue protocol](../language_teacher_cache/LIFETIME.md) · [Measured schedule replay](../language_teacher_cache/lifetime.json)

| Storage policy | Captures | Exact hits | Peak cache FP16 GB | Peak cache plus checkpoint budget FP16 GB |
|---|---:|---:|---:|---:|
| Original order, global last use | 261,131 | 2,439,819 | 72.23 | 129.07 |
| Original order, reset at seed boundary | 267,379 | 2,433,571 | 69.51 | 129.07 |
| Original order, reset at every fit | 2,673,790 | 27,160 | 1.19 | 60.90 |
| Original order, cache WikiText within seed and stream other corpora | 2,530,411 | 170,539 | 10.15 | 69.68 |
| Original order, recompute and discard every batch | 2,700,950 | 0 | 0.00315 | 60.46 |
| Hypothetical grouping by seed and corpus, then all methods | 267,379 | 2,433,571 | 51.68 | 112.08 |

The original global cache peak occurs on the third seed's ordinary-KD IMDb job. The largest combined original-order footprint occurs later, on the fifth seed's WikiText distance job, after more optimizer checkpoints have accumulated. In FP32 the original global last-use policy peaks at 144.47 GB of cache; the combined same-job envelope reaches 198.42 GB. Keeping only WikiText across methods is one bounded option that preserves the original order. Whole-fit regeneration can also conserve space but retains roughly 1% of visits. The hypothetical grouping changes the registered order and illustrates a largest single seed/corpus working set. It does not authorize any scheduling change. [Full per-policy figures](../language_teacher_cache/lifetime.json)

The separate checkpoint scenario uses 364,170,975 bytes per complete student plus Adam restart checkpoint, from the producer's native analogue. Retaining all 165 would use 60.09 GB. One concurrent atomic replacement raises the checkpoint-only reservation to 60.45 GB. The fixed teacher weight source already occupies 0.548 GB on disk and was present when free space was measured. The combined column takes each job's own cache high-water mark plus its current checkpoint, its atomic replacement and all previously retained endpoints. It then takes the maximum across jobs, so it is a conservative within-job envelope. Metadata, unrelated writers and an additional 1.95 GB illustrative journal forecast are excluded. Against 112.10 GB free at this replay, the original 72.23 GB last-use cache fits as an isolated component, while retaining all optimizer endpoints under the combined policy exceeds free space. The hypothetical grouping's 112.08 GB envelope would also exceed the measured free space once the journal is included. Checkpoint retention, eviction and GPU parity all require their own operational decision. A nonmutating first/last interval sweep and independent analytical identities verify the occupancy calculations. [Replay implementation](../language_teacher_cache/liveness.py) · [Independent occupancy check](../language_teacher_cache/check_lifetime.py)

## Reproduction and use

Execute from the named role worktree using the project Torch environment, on logical CPU 2. A clean replay can use fresh output paths for each phase. The two serialized hidden files and the paired CPU result are retained beside the code. Verify every entry against the stored file SHA-256. The standalone check never changes the default language trainer or calls GPU code.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$r = 'workstreams/quantum_extensions/language_teacher_cache'
& $py -B -X utf8 "$r/bench.py" run --output "$r/replay"
& $py -B -X utf8 "$r/validate_cache.py" --run "$r/replay" --out "$r/replay-guards.json"
& $py -B -X utf8 "$r/size.py" --census-dir $producerCensus --out "$r/replay-sizes.json"
```

The producer census SHA-256 is `15e2a2c15187e8ff1f137a0af53a05b8877901aec551e6cb76e0af6391bccde0` in the reproduction worktree's `artifacts/rep002-p1-prep-20261122` directory. Code for the timed run was frozen at `74ecf5d`. The worktree also committed an unrelated EXT-004 custody correction while the process was active; the recorded final Git tip includes that correction, with identical benchmark and cache source. Additional guard and accounting code is `dbd024a9bd4870264eb31cf89b95045a7b641470`. CPU conformance, storage counts and a bounded engineering forecast are the only claims here. B4×512 FP16 CUDA semantics, stream contention, transfer, actual disk readahead, per-method speed and the source experiment's end-to-end duration all require a separate device-specific test before operational adoption.
