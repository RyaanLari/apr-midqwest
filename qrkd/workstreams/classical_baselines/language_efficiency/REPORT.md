# EFF-LM-01 · WikiText-2 R1 relation profiling

On the four frozen fit pairs, the grouped-wire implementation reduced median CPU forward and backward time with a new semantic plan charged to every call. It took **5.242 ms vs 8.559 ms in FP32** and **1.344 ms vs 2.543 ms in FP64**. The cached-bin implementation was faster on the real FP32 workload, at 4.794 ms with preparation. The frozen cross-precision selection rule chose grouped-wire. Both are optional profiling paths. [Protocol](PROTOCOL.md) · [Evidence and hashes](evidence.json)

## Same relation, fewer intermediate features

The native trigonometric kernel already computes the pair differences and reductions across wires in one vectorized expression. Its surrounding semantic adapter additionally materializes paired 32-bin values. The subsequent R1 loss uses only the corresponding indices. The cached-bin fallback binds the same student/teacher occurrence order without constructing those redundant feature tensors and uses the original bin means, normalization and wire reductions. Grouped-wire also folds the bin mean and wire sum into four hidden-row sums. At width 384 or 768, wire q receives every raw coordinate from bins q, q+4, …, q+28, each multiplied by 1/((width/32)√32). The squared-cosine product uses the corresponding four projected coordinate differences.

The fit fixture is corrected WikiText-2 train row22064, first 128-token window, offsets 1, 42, 85, and 126, with seed-104729 initial student and the pinned GPT-2 teacher. It evaluates (0,1), (1,2), (0,1), (2,3) in that order. Repeated edges contribute once per occurrence to weighted mean Huber and accumulate their gradients back to both endpoints. The same real hidden values were used in both precisions. FP64 promotes the saved FP32 model features before relation arithmetic.

Against the independent coordinate oracle, grouped-wire's maximum FP32 student and teacher value errors were 1.18×10⁻⁷ and 2.53×10⁻⁷. The signed raw student VJP and weighted Huber raw student gradient errors were 1.52×10⁻¹⁰ and 4.06×10⁻¹². In FP64 the latter errors were 1.08×10⁻¹⁹ and 6.62×10⁻²⁴. The duplicate values matched exactly. Reordering teacher raw rows and rebinding their semantic keys preserved the loss and student gradient bitwise. All weighted Huber calls used detached teacher values. The test independently verifies both role computations without treating teacher diagnostic gradients as training gradients.

## Time and storage

Twelve rotating blocks of 96 calls per arm followed 24 warmup calls per arm. The host was an i7-1065G7 with four physical and eight logical CPUs, concurrent workload, logical CPU 3 affinity and one Torch/intra-op and one inter-op thread. The relation-only timings include both roles' grouping and kernels and student autograd, starting at already selected raw hidden rows. Forward includes the loss and live graph construction. All times are ms per four-pair call. Component medians and total medians are computed independently across blocks.

| Precision | Implementation | Forward | Backward | Warm total [IQR] | One plan per call | One plan per 96 calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | Native | 5.711 | 2.848 | 8.559 [5.991, 11.250] | 8.559 | 8.559 |
| FP32 | Cached bins | 2.092 | 2.034 | 4.108 [3.390, 6.760] | 4.794 | 4.111 |
| FP32 | Grouped wire | 2.529 | 2.313 | 4.482 [3.738, 7.788] | 5.242 | 4.490 |
| FP64 | Native | 1.611 | 0.915 | 2.543 [2.329, 3.027] | 2.543 | 2.543 |
| FP64 | Cached bins | 0.746 | 0.675 | 1.422 [1.359, 1.575] | 1.716 | 1.428 |
| FP64 | Grouped wire | 0.616 | 0.594 | 1.191 [1.117, 1.279] | 1.344 | 1.192 |

One-plan preparation medians were 0.356 and 0.162 ms in the separately timed FP32 and FP64 blocks. Pair-normalized grouped warm costs were 1.121 and 0.298 ms per occurrence. Grouped one-plan medians were 1.63× and 1.89× faster than native. Several FP32 block ranges overlapped and the FP32/FP64 runs occurred serially under changing host load. The timings characterize separate within-precision comparisons on this host.

| Precision | Method | Saved autograd storage excluding inputs/plan | Traced incremental peak | Reusable plan |
| --- | --- | ---: | ---: | ---: |
| FP32 | Native | 336 B | 13,388 B | 0 B |
| FP32 | Cached bins | 224 B | 6,676 B | 128 B |
| FP32 | Grouped wire | 224 B | 6,216 B | 128 B |
| FP64 | Native | 576 B | 26,704 B | 0 B |
| FP64 | Cached bins | 448 B | 13,344 B | 128 B |
| FP64 | Grouped wire | 448 B | 12,432 B | 128 B |

Saved storage counts unique autograd-saved backing allocations. Torch's separate untimed CPU profiler reports the incremental tensor allocator peak above pre-existing tensors, including the terminal raw student gradient allocation. Candidate plans were already resident. Python objects, process RSS and CUDA allocation are outside these measurements. The 64-copy synthetic case uses 256 pair occurrences and has no additional independent WikiText observations. After charging one preparation per call, median native/cached/grouped totals were 10.001/5.631/5.367 ms in FP32 and 6.564/3.811/4.445 ms in FP64. The full block timings, allocator peaks and times per pair are in the raw receipt.

## Optional device replay

Use the small helper in r1.py with the upstream selected student/teacher raw rows. Bind each role's semantic key order and the exact ordered pairs with prepare_pairs, passing the actual device such as cuda:0. Call weighted_loss with the resulting plan. The default computes 0.025 times mean Huber with delta and input scale both one. Charge plan creation for each unique semantic binding or separately declare its amortization. The helper recomputes teacher relations for the given hidden rows. A GPU-only timing replay must verify value and student-gradient parity on that device, synchronize timing and retain native eager R1 as its comparator. This profile contains no training, end-to-end timing, laptop GPU work, development or official scores. Nothing in the completed or registered C01 runs changes.

## Reproduce

Use frozen source deca5a8c4e8e292fabab6fc408148c5d144edc7c and Git access to the M1 commit 499ef38. Run from the worker worktree with a fresh output directory and CPU3 available.

~~~powershell
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/classical_baselines/language_efficiency/benchmark.py artifacts/eff-lm-01-replay
~~~

The first attempt exported a categorized plot timeline because Torch requires a .raw.json.gz suffix for raw allocation events. The resulting parser error and retained plot are indexed in the evidence. The correction affects export only. The completed replay used 119.25 seconds of program wall time after imports, with 77.72 process CPU-seconds including imports.
