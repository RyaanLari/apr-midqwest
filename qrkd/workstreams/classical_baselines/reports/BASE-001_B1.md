# BASE-001 B1 classical loss references

## Identity and question

Numerical correctness for C01 and C02 under BASE-001-v1. Worker thread
`01a20188-578d-7c50-9e0a-8b861cdf3f46` froze code, fixture and protocol in
`0a7e8967439b50a626d58200def4c23ceb4d94d7` before running the tests. The run began
2026-11-22 at 04:42 UTC (2026-11-21 at 22:42 Central). These are the first
BASE-001 results. The testable hypothesis was agreement of baseline forward
values, student derivatives and a weighted SGD update with independent
deterministic references at predefined tolerances.

## Method and provenance

| Object | Identity | Evidence |
| --- | --- | --- |
| Output distillation | S06 arXiv:1503.02531v1 §2 and S07 arXiv:1904.05068v2 Eq. 2 | [S06](https://arxiv.org/abs/1503.02531v1), [S07](https://arxiv.org/abs/1904.05068v2) |
| RKD | S07 arXiv:1904.05068v2 Eqs. 5–10, with selected tuple multisets and explicit weighted-mean reduction | [S07](https://arxiv.org/abs/1904.05068v2) |
| Gram-row | S08 arXiv:1907.09682v2 Eqs. 2–4, with a single supplied layer | [S08](https://arxiv.org/abs/1907.09682v2) |
| Trig-r1 | Provisional S01 written one-repetition full fidelity, with the starter oracle's interleaved grouping | [qrkd_arxiv_v1_text](../../../research/specifications/qrkd_arxiv_v1.json) |
| Classical definitions and API | BASE-001-v1 and differentiable CPU PyTorch | [Protocol](../../../research/protocols/BASE-001_v1.md), [module](../../../src/qrkd/baselines.py) |
| Data | Synthetic logits of shape 2×2×3, student features 4×4, teacher features 4×6, fixed masks, ordered tuple indices, cotangents and coefficients | [Resolved fixtures](../../../configs/experiments/base_001_reference.json) |
| Independent reference | Scalar log normalization, geometry and losses, central differences with step 1e-6, and dense state overlaps for trig-r1 | [Test and replay code](../../../tests/test_baselines.py) |
| Run | `base-001-b1-reference-20261122T044138Z`, PID 12032, clean code commit | [Tracked evidence index](../../../research/evidence/BASE-001_B1.json) |

The fixture used three valid predictions, seven selected kernel pairs, six
selected distance pairs and five angle triplets. The pair lists include
repetition, reversed orientation and a diagonal where permitted. Selected
weights include zeros. Common row permutations, unequal feature widths,
collapsed distances, zero-length edges, empty tuples and float32 saturated
logits had direct checks. Teacher logits, teacher features and relation weights
received no gradients in the corresponding liveness checks.

The task loss takes the arithmetic mean over valid pre-aligned prediction rows.
Output KD computes T² KL(teacher ‖ student) and the objective applies each
configured outer coefficient once. At T = 2.25, the fixture's
outer KD coefficient 0.27 therefore multiplies the raw
KL by 1.366875. The task, distance, angle and
kernel alignment coefficients were 0.63,
0.31, 0.52, and
0.19, respectively. These coefficients were chosen
for verification. BASE-002 owns tuning.

## Results and uncertainty

All eight baseline test cases passed. Errors below are maximum absolute
differences from the stored independent references. Forward comparisons
used 1e-11 absolute and relative tolerance in float64. Numerical derivative
and SGD checks used 2e-7 absolute and relative tolerance in float64.
The saturated float32 checks used 1e-5 absolute and relative tolerance.
These deterministic fixtures have no sampling confidence interval.

| Relation | Ordered pair value error | Input VJP error | Alignment gradient error |
| --- | ---: | ---: | ---: |
| linear | 1.110e-16 | 1.801e-10 | 1.553e-11 |
| gram_row | 8.327e-17 | 7.890e-11 | 5.375e-12 |
| cosine | 8.327e-17 | 1.298e-10 | 3.085e-12 |
| rbf | 8.327e-17 | 1.298e-10 | 1.986e-12 |
| polynomial | 8.882e-16 | 1.467e-9 | 4.838e-10 |
| trig_r1 | 4.441e-16 | 1.678e-10 | 1.366e-11 |

| Task term | Loss value error | Student gradient error |
| --- | ---: | ---: |
| task | 0 | 1.067e-10 |
| output_kd | 0 | 2.008e-10 |
| rkd_distance | 3.903e-18 | 1.924e-12 |
| rkd_angle | 2.776e-17 | 2.199e-11 |

The combined objective was 0.8797705794747408 and agreed
with the scalar reference to the recorded precision. One SGD step matched
within 4.945e-12 on logits and 3.430e-13 on
features. The detached negative control left the student gradient absent,
where the live linear relation had gradient norm
0.613143.
The symmetric kernel matrices were PSD in the four-row fixture within the
declared tolerance. The asymmetric normalized Gram relation also
differentiated through features outside the selected pair via its row norm.

## Resources and deviations

The frozen run used Python 3.11.11, PyTorch 2.5.1 on CPU with two intra-op
threads and one inter-op thread. The measured check interval was
5.138 seconds of wall time and
3.625 process CPU seconds.
Peak memory was unmeasured. The numerical protocol used no GPU, model
checkpoints, dataset split, paid compute or confirmation access. The output
of `importlib.metadata.version("numpy")` was 2.4.4 in the run environment.
A separate import printed NumPy 1.26.4. The baseline checks required no NumPy
operations.

The frozen baseline tests passed without protocol deviations. The broader
`scripts/run_tests.py` suite recorded 50 tests, with these eight baseline
tests passing and six failures or errors in the unchanged operations suite.
One report-viewer assertion differed in Windows CRLF handling, one symlink
test lacked privilege and four temporary Git setup tests errored on a missing
`GIT_CONFIG_VALUE_0`. The same six checks failed in a second diagnostic
invocation, whose output is retained as `regression-checks.txt`. Those
operation sources have no diff from the assigned base.

## Interpretation and independent review

The evidence supports the scoped formulas and the live student derivative
path on the recorded fixtures. It leaves method quality and compute
tradeoffs open. Row-normalized Gram uses the full normalization context.
The trig-r1 kernel applies to the named one-repetition full fidelity
construction. Higher repetition, projected measurements, mixed-precision
training, and a throughput comparison require additional evidence.

C01 and C02 remain open. Independent review is pending. No active jobs
or checkpoints remain. TRAIN-001 can integrate these primitives after its
other prerequisites are accepted. BASE-002 can use the pilot and then
compare matched tuning budgets, with ordinary KD and non-teacher
regularization controls carried into the learning comparisons.

Replay from the exact code commit in a checkout of this worktree. Replace
`<unique>` with a fresh run suffix.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& 'C:\Users\Ryaan\.conda\envs\ece313\python.exe' -X utf8 tests/test_baselines.py --evidence-dir 'artifacts/base-001-b1-replay-<unique>'
```

The raw manifest SHA-256 is `2cf8c586cce7e87346229e4230678135dbae52d15d9a24f369d9193262d9aa6a`. The tracked index links the
worker evidence and the canonical artifact destination.
