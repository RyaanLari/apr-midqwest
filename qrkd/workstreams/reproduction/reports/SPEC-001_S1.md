# SPEC-001 · S1 · Which feature objects correspond?

**2026-11-22 UTC · A03 · reproduction workstream.** A shared row number in the paper’s proposed 32-coordinate reshape identifies a different physical object for 24,564 of 24,576 in-range row numbers at the reported GPT-2 widths. Sampling from the larger teacher row set also permits indices outside the student tensor. Comparable teacher and student relations therefore require an explicit object identity and pair list. The [specification](../../../research/specifications/features/SPEC-001-S1.md) gives the paper-based diagnostic and four campaign adapters with separate method IDs.

## Source and method

ArXiv v1 Appendix C and the indexed revised OpenReview Appendix C report a (4,512,768) final hidden tensor reshaped to (49,152,32) and four sampled rows. Section 4.1 gives the student width as 384, yielding 24,576 rows under the same operation. Neither manuscript supplies the student-side row map, individual pair list or token/padding IDs. These observations use the accepted [source freeze](../../../research/specifications/source_audit/SRC-001-S1.md).

For example, with zero-based indexing, teacher row 12 identifies batch 0, token position 0, chunk 12. Student row 12 identifies batch 0, position 1, chunk 0. Row 6144 crosses a batch boundary on the student side. The derivation and exhaustive enumeration agree on the 12 physically matching tuples. This conditional result does not establish how the authors trained their models.

The repaired token adapter identifies each object by sample/window, document, absolute position and token ID. It averages the entire ordered hidden width into 32 bins. An alternative maps a common number of relative bands per token into 32 coefficients per band. For images, explicit member sets identify groups. A group can yield one flattened CHW vector or one channel vector per registered spatial position. Both preserve the distinct channel widths of teacher and student. Each side resolves the ordered endpoint keys to its own local indices. Layer identifiers, inputs, masks and grouping assumptions are specified in the [feature implementation](../../../src/qrkd/features.py) and [fixtures](../../../tests/test_feature_correspondence.py).

## Checks from stored metrics

| Fixture | Observation |
| --- | --- |
| All shared native row indices | 12 / 24576 decode to the same (batch, position, chunk). |
| Same pair, different physical layout | First pair resolves to teacher rows (3,0) and student rows (0,2). Both return endpoint labels (4,1). Duplicate, reversed and self-pairs maintain their declared order. |
| Coordinate truncation control | A +12 change at the final coordinate of a 384-wide student altered the final pooled bin by 1; the 32-coordinate prefix changed by 0. Swapping first and last channel changed the two endpoint bins by approximately +31.917 and −31.917. |
| Whole-group vs spatial object | Grouped CHW retained all 12 teacher coordinates in the 2-channel fixture. At the selected spatial cell the teacher vector is [11,17] and the student vector is [11]. The constituent sample set and spatial site match. |
| Student directional derivative, signed repeated pairs | Autograd 0.14564599031335784, central difference 0.14564599031471892, absolute error 1.361e-12 against a frozen limit of 1e−8. Student gradient norm 0.01676252. Teacher gradient absent and zero nonzero entries on the masked student position. |

The tests also reject misaligned token metadata, missing keys, invalid indices, duplicated identities, arbitrary nondivisible widths, incomplete image partitions, and incompatible grid specifications. A separate image scatter fixture checks the gradient at each original group member and channel under a signed repeated draw.

All 7 focused tests passed. Repository regression coverage comprised 50 tests, including one existing Windows symlink test skipped for lack of symlink creation permission. The focused run used Python 3.11.5, PyTorch 2.7.1+cu118, float64 derivatives and at most two CPU threads. Fixture wall time was 1.093 seconds, with 0.3125 process CPU seconds. No accelerator, training data or paid compute was used. Memory and token usage were unmeasured.

## Interpretation and reproducibility

For a chosen adapter, corresponding objects are now explicit and executable despite unequal widths or row permutations. Meaningful model comparisons still require the data loader to supply the correct context, tokenization and image registration. Contiguous bin means impose a hidden-coordinate ordering convention. The tail and permutation controls demonstrate that dependence. This test does not establish that particular hidden channels carry comparable information or that a repaired mapping improves learning.

Protocol commit `2566fb459d193d18bf0de5cfc974ecefe99c3651`, implementation and fixture commit `83dc34e9f2147e188299ad0fb2aa787216884b8a`. Code ran with a clean tracked tree. [Frozen protocol](../../../research/protocols/SPEC-001-S1.json) · [Evidence and hashes](../../../research/evidence/SPEC-001-S1.json)

```powershell
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 workstreams/reproduction/run_spec001.py --out artifacts/SPEC-001-S1-replay
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 scripts/run_tests.py
```

The replay directory must be fresh. Compare its metrics.json to the retained SHA-256 `2e2f7f6e3b896800d6e39134f6f2daf8e9a08bc5655bc81bfcf7a2e098d6eb35`. Run metadata includes fresh process, timing, and commit information. The original checks and logs are under `artifacts/SPEC-001-S1-20261122`. No protocol deviations or active jobs. Proposed A03 outcome is **supported for the tested campaign correspondences**, pending independent review. Author code or saved teacher/student pair IDs would be required to resolve the historical pairing. Downstream experiments must record the specific feature method, tap, masks, pair keys and actual draws.
