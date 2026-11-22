# Does the teacher’s hidden geometry follow its own predictions?

Across 24 previously enrolled WikiText-2 training positions, native R1 and full-hidden cosine both had mean Spearman correlation **0.629** with differences between the teacher’s next-token distributions. Row-L2 R1 reached **0.667**. Its mean gain of 0.038 over native R1 had a two-sided joint endpoint-permutation tail of **0.824**. These six windows provide little evidence that row normalization improves predictive alignment over native R1.

| Six-window mean | All six unique pairs per window | Native ordered occurrences 01, 12, 01, 23 |
| --- | ---: | ---: |
| Native R1 vs JS | 0.62857 | 0.48148 |
| Row-L2 R1 vs JS | 0.66667 | 0.55556 |
| Full-width cosine vs JS | 0.62857 | 0.40741 |
| Row-L2 minus native | +0.03810 | +0.07407 |
| Two-sided paired tail | 0.82419 | 0.68750 |

JS is the Jensen–Shannon divergence in nats between the complete 50,257-way next-token distributions at temperature two. The 36 distances ranged from 0.10504 to 0.61778 nats. Native R1 and cosine reached the same mean with different rankings across windows. For example, at B4 index 73, Spearman was +0.086 for native R1, +0.143 for row-L2, and −0.257 for cosine. The corresponding all-edge upper-tail counts were 254,156, 58,230 and 178,430, each over 191,102,976 (=24⁶) whole-endpoint relabelings. Shared endpoint identity induces edge dependence. The independent replay preserved that dependence as well as the doubled first edge on the native graph. All 24 permutations were eligible in each actual window. A synthetic tie fixture retained 20 of 24 under the prespecified duplicate-edge rule. [Full per-window and null results](field.json)

The prerelease review authenticated all 24 unshifted predictor taps at the output of GPT-2’s final layer norm and the bias-free tied output embedding. The CPU actor streamed the frozen checkpoint, loaded its original `wte.weight` matrix and projected six sets of four hidden rows. The hand-calculated two-category JS benchmark reproduced 0.19274475702175742 nats. The independent explicit-state and full-width reference agreed with all six historical hidden geometries within 7.78e−16. One real coordinate from B4 10, predictor offset 1343, vocabulary ID 0, was −116.89120483 in FP32. The peer’s independent FP64 sum of that predictor’s 768 products gave −116.89123355. The relative discrepancy was 2.46e−7. The independent review checked the scalar bytes, row/weight/output identities and arithmetic. Full logit arrays remain with the peer. [Source verification](SOURCE_REVIEW.json) · [Original file and scalar custody](custody.json)

The head-only job took 4.953 seconds externally and used 1,646,272,512 peak job-committed bytes. It used one CPU core, 24 training predictor positions from six articles, six vocabulary-head calls and zero transformer forwards or optimizer updates. The graph references quantify these fitting rows only. They do not measure whether a student learns more effectively, and did not alter any learning gate. [Signed decision](FIELD_REVIEW.json)

Run the following from the worktree with NumPy and psutil installed. The review reads Git blobs and uses no teacher model.

```powershell
python -B workstreams/quantum_extensions/language_predictive_review/check.py
python -B workstreams/quantum_extensions/language_predictive_review/field.py --commit 7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4 --path handoff/language-minilm-v1/peer/w2-pred-geom-pre/result.json
python -B workstreams/quantum_extensions/language_predictive_review/custody.py
```
