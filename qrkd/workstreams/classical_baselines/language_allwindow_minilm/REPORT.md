# Coverage-matched MiniLM CPU preparation

The all-window adapter passed the synthetic native-loop checks and reproduced the signed expanded-R1 support on **508 windows and 2,030 ordered edge occurrences**. The first four calibration B4s each contain 16 occurrences. This comparison remains conditional on the existing W2-COVER-R1 result. No score or fitted update entered this preparation. [Protocol](PROTOCOL.md) · [Synthetic and signed-metadata checks](checks.json) · [Source hashes](evidence.json)

Each native B1 with m eligible occurrences contributes its raw MiniLM mean multiplied by m divided by the B4 occurrence count. The global coefficient is applied once. The frozen sparse objective keeps its QQ/KK/VV routes, 12 heads, causal support, same-role scaling and teacher-to-student KL. For four valid anchors, each of the four ordered queries sees respectively 2, 3, 2 and 4 distinct keys. Short rows preserve the repeated query and have no cross-window support. Ordinary KD uses its native temperature, mixture and token denominator. The λ0 path calls the native update unchanged. The all-empty path returned identical pure-KD gradients, and the toy scaler invoked no optimizer step.

| Synthetic diagnostic | Result |
| --- | ---: |
| Ordered occurrence counts across four B1s | 0, 2, 3, 4 |
| Native-vs-adapter λ0 base loss and parameter gradients | Exactly identical |
| Maximum joint CE+KD+MiniLM gradient error vs direct independently masked calculation | 7.45e−9 |
| Correct raw logical KL with occurrence weighting | 0.02602518 |
| Incorrect equal mean of active B1 means | 0.02585953 |
| Correct B4 projection-relation parameter L2 after summing B1 gradients | 0.00717755 |
| Incorrect root-sum-square of separate B1 norms | 0.00738240 |
| FP32 achieved four-anchor norm ratio on synthetic inputs | 0.9999999974 |

The check used synthetic small decoder-shaped modules with actual projected widths and called the unchanged native CE/KD and backward loops. A deliberately shared projection parameter distinguishes the B4 vector norm from the per-window root-sum-square calculation. Its absence made the first negative-control fixture insufficiently discriminating. Adding that synthetic parameter fixed the witness. The adapter formula remained unchanged; captures now also report dtype. Future and unselected positions did not affect the targeted earlier query. The teacher had no gradient. A tied parameter alias was counted once. Missing anchors and zero-coverage calibration data were rejected.

The signed fit-tape check consumed previous metadata only. Placeholder token IDs exercised native absolute predictor positions and ordered-pair counts. That check does not recalculate real token IDs or real full-parameter gradients. The supplied CPU command independently authenticates those fit inputs, initializes the original seed, measures four allowed gradient batches and stops with no optimizer or data scoring. I checked its CLI without loading the models on this host. The GPU calibration and any training remain separate and conditional. The synthetic coefficient is a test output.

## Integration

The adapter exposes plan_windows, train_update, calibration_batch and calibrate. Supply the pinned native module and sparse MiniLM objective as arguments. The optional active train_update preserves the native loop, adding only the row-scaled relation term. It uses a scoped module interception and assumes a single native update owner in the process. Per-row identity/projection capture and trace costs belong to measured complete-step work. Widths are pinned to the current GPT-2 models and microbatch-one B1, with no cross-row relation. Real runs should retain per-row and total counts, causal keys, dtype, coefficient, exact fit and evaluation ownership, and measured runtime.

A coverage-matched comparison means the same selected windows and query occurrences. The MiniLM class uses a projected QKV tap and a distribution over causal prefix anchors including self, while R1 uses final hidden taps and endpoint pairs. Their gradients can differ in direction and later scale; the calibration matches initial relation strength only. The current signed R1 evidence already showed an all-window versus sparse gradient norm ratio of about 0.532 at the same scalar weight in the first real batch. It supplies a reference magnitude check, not a MiniLM calibration result. [Prior signed R1 result](../../tensor_networks/language_coverage_review/REPORT.md)

## Replay

Run the synthetic check from this worker worktree, with the signed metadata Git objects available and a fresh output path.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$code = 'workstreams/classical_baselines/language_allwindow_minilm'
& $py -s -B -X utf8 "$code/check.py" artifacts/w2-allwindow-minilm-synthetic.json
~~~

Optional four-fit-batch CPU verification on a separate host with the already pinned fit/model bytes. It reads the training payload and model/tokenizer, validates exact schedule and initial weights, probes gradients and writes only the fit receipt. No model or optimizer checkpoint is written. The owning device runner still measures its own coefficient at the prospective device and precision.

~~~powershell
& $py -s -B -X utf8 "$code/fit_cpu.py" $pinnedFitLedger $pinnedGPT2Model artifacts/w2-allwindow-minilm-cpu-fit.json
~~~
