# 2026-11-22 · R1 optimizer influence fell at the two replayed endpoints

The RTX 4070 Laptop completed **24 of 24 fitting-only measurements**. The replay used two preselected pilot seeds, each at initialization, ordinary KD step 127 and normalized R1 step 127. Each state used the same four fitting batches at steps 1, 43, 85 and 127. Relative change in a cloned AdamW displacement fell in **all 16 trained-state comparisons** with the matching cold state and batch. The isolated weighted R1 gradient ratio fell in **14 of 16**. The R1 derivative was finite and nonzero in all 24 cells. [Independent field review](../../workstreams/quantum_extensions/language_small_effect_grad_review/FIELD-REVIEW.md) · [Producer result](../../workstreams/experiments/language_small_effect_grad/RESULT.md)

| Pilot seed | Replayed state | Weighted R1 gradient / CE+KD gradient norm | Relative AdamW displacement change |
| --- | --- | ---: | ---: |
| 1109163036 | Initialization | 0.8489% | 6.4170% |
| 1109163036 | Ordinary KD, step 127 | 0.01337% | 0.02533% |
| 1109163036 | Row-L2 R1, step 127 | 0.01380% | 0.02525% |
| 1459189960 | Initialization | 5.0858% | 15.8536% |
| 1459189960 | Ordinary KD, step 127 | 0.01553% | 0.01751% |
| 1459189960 | Row-L2 R1, step 127 | 0.05501% | 0.02023% |

Each row is a four-batch median. The optimizer column divides the norm of the difference between the two hypothetical displacements by the ordinary AdamW displacement norm. Both isolated-gradient increases occurred at seed **1109163036**, fitting batch **127**, where it rose from **0.948%** cold to **1.433%** after KD and **1.220%** after R1. The optimizer displacement ratio still fell in both comparisons. [Cell values and replay](../../workstreams/quantum_extensions/language_small_effect_grad_review/FIELD-REVIEW.md)

The native combined backward followed a different numerical path from adding the separately measured gradients in FP32. The residual between those calculations was **0.00801–0.03556% of the ordinary gradient norm**. Relative to the isolated auxiliary norm, its median was **0.712% at initialization**, **112.6% after KD** and **112.5% after R1**. The cloned-update comparison therefore used the native combined backward. The diagnostic covers only initialization and the step-127 endpoints for two seeds. It cannot locate the change along training or predict any effect on development loss. Live training updates and new development scores were both zero. [Precision and independent accumulator checks](../../workstreams/quantum_extensions/language_small_effect_grad_review/FIELD-REVIEW.md)

The measured outer invocation was **53.125 s**, bringing the language wave to **3,483.299 of 14,400 s**. A separate fitting-journal replay and a possible earlier-dose study are in preparation. The eleven-pair confirmation and the signed offline presentation retain their original scope. [Native observer](https://github.com/RyaanLari/qrkd/blob/4e070daa0ef220940025621ee5d0f8a148c52d7a/handoff/language-small-effect-v1/peer/device/p8-grad/return/observer.json) · [Live wave](../../state/language_wave.json) · [Confirmation synthesis](../WAVE_08.md)
