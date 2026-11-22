# Addendum · Physical hidden rows and native FP32 gradients

**All 48 selected FP32 hidden rows reproduced the six-case result from the physical inputs.** Batches 10 and 115 pass the joint criterion. The other four fail on teacher scores while their student-gradient discrepancies stay within the registered limits. Batch 73 has the largest teacher score error, 0.02438805. The new accession closes the active-source gap identified in the [original review](ASSESSMENT.md). [Per-case raw replay](selected_rows.json)

| Maximum discrepancy across six cases and both formulas | Absolute value |
| --- | ---: |
| Raw FP32 hidden rows promoted to FP64 → wire separations, versus peer FP64 | 5.55e−16 |
| Raw rows → independently evaluated scores, versus peer FP64 | 7.77e−16 |
| Newly evaluated FP32 student and teacher scores, versus peer FP32 | 5.96e−8 |
| Newly evaluated FP32 weighted Huber loss, versus peer FP32 | 2.33e−10 |
| Native-geometry FP32 versus independent FP64 weighted-Huber gradient, per raw coordinate | 5.27e−12 |
| Native-geometry FP32 versus independent FP64 signed-score gradient, per raw coordinate | 5.71e−10 |

The archive contains twelve little-endian FP32 arrays with four hidden rows each. Reading the exact Git blob at `a69940bce95e3c8dee7cd549c56710431d875689` gave 113,518 bytes, SHA-256 `2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460`. I rehashed all twelve NPY members, their 110,592 numerical bytes and each of the 48 individual rows. All matched the manifest, source inventory and enrolled fit-document and predictor-offset identities. The extractor on the peer verified the complete six original archive digests before taking rows 63, 84, 105 and 126 of physical window zero. Independent custody here covers every active raw hidden row. The full original B4 archives, including inactive hidden values and peer FP32 gradient arrays, remain on the peer host. [Custody and raw verification](verify_rows.py)

For each case, I perturbed all 1,536 active student coordinates for each of the two kernels and both objectives. The independent FP64 method evaluates local Ry-state overlaps explicitly and differentiates using complex steps. A separate Torch FP32 path computes the 32 contiguous means, scales each bin by 1/√32, differences the native pairs, sums each group onto four wires, and backpropagates through both ordered losses. The teacher has a gradient sentinel at input and is detached in the objective. Inactive entries in the reconstructed [4,128,384] tensor were filled with 3.125, giving every inactive input a finite, nonzero sentinel. All 195,072 inactive coordinates per case had exactly zero gradient, and the teacher gradient was absent. The active source values, masks and fixed graph make this a complete derivative calculation for the objective. [Verifier](verify_rows.py) · [Input origins](numeric.json)

Both full-gradient comparisons were also checked against the remote FP32 summaries. A strict cross-host diagnostic on the derived Huber gradient angle missed once, on batch 52. The local angle was 0.494341995° and the peer angle was 0.494355306°, an absolute difference of 0.000013311°. This is the only original scalar comparison outside its initially chosen tolerance. The record preserves it. The independent coordinate tolerances were 3e−7 for gradients and 3e−6 for scores and loss throughout. The scientific cutoffs stayed fixed.

To interpret this discrepancy, let two machines' errors relative to the same FP64 raw gradient be bounded by e₁ and e₂ in maximum-coordinate norm. Up to 1,536 coordinates are active, giving an L2 distance bound E=√1536(e₁+e₂) up to the recorded FP64 comparison allowance. For two nonzero vectors x,y the chord distance between unit directions is at most E/√(‖x‖‖y‖), since ‖x−y‖²=(‖x‖−‖y‖)²+‖x‖‖y‖‖x/‖x‖−y/‖y‖‖². Convert that chord to its angle and add the bounds for R1 and Gaussian. Batch 52 gives a cross-host angular bound of 0.000147511°. The discrepancy is inside this propagated bound. Its source could include FP32 reduction and numerical-kernel differences; the checks do not isolate one cause. [Strict misses and propagated bounds](selected_rows.json)

The first raw replay at `94b2165b1decb662069fad5be4d97bdf986a4faf` stopped on that batch-52 angle diagnostic. The succeeding replay at `f0792326f6268e991864cef8302454788eeb93eb` retained all original checks and records the miss alongside the bound. This review ran on one CPU thread with zero model forwards or optimizer updates. The interpretation of the peer's component timings and the finite six-case selection is in the initial report. [Signed addendum](REVIEW-R2.json)

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
& $py -s -B -X utf8 workstreams/quantum_extensions/language_r1_approx_remote_review/verify_rows.py
```
