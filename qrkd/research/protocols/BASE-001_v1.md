# BASE-001-v1 classical loss references

Task BASE-001, attempt B1, questions C01 and C02. This is a numerical correctness
protocol. It uses deterministic synthetic fixtures and consumes no development or
confirmation split. Planned resource allocation is up to two CPU cores.

## Definitions and provenance

| Term | Executable definition | Provenance |
| --- | --- | --- |
| Task | Mean hard-label cross-entropy over valid aligned predictions at temperature 1 | S06 arXiv:1503.02531v1 §2 |
| Output KD | Mean per-prediction KL(teacher \|\| student) from log-softmax logits at common temperature T, with T² inside the term | S06 arXiv:1503.02531v1 §2 and S07 arXiv:1904.05068v2 Eq. 2 |
| RKD-D | Euclidean distances for distinct row identities, divided by the independently computed teacher or student mean distance on the selected pairs | S07 arXiv:1904.05068v2 Eqs. 5–8; multiset/weighted reduction is a campaign option |
| RKD-A | Dot product of both unit edge vectors for triplets (endpoint, center, endpoint), with distinct row identities | S07 arXiv:1904.05068v2 Eqs. 9–10 |
| Linear | Inner product of two rows; also an entry of the raw Gram matrix | Campaign reference |
| Gram-row | Inner product divided by the L2 norm of the first row's full Gram row | S08 arXiv:1907.09682v2 Eqs. 2–4; full ordered pairs and squared loss recover the single-layer form |
| Cosine | Inner product of L2-normalized feature rows | Campaign reference |
| RBF | exp(-gamma times squared Euclidean distance), gamma > 0 | Campaign reference |
| Polynomial | (gamma times inner product + offset)^degree, gamma > 0, offset >= 0, positive integer degree | Campaign reference |
| Trig-r1 | Product of cos²((a_q - b_q)/2); a_q and b_q sum coordinates q, q+n, ... in each row | Written one-repetition full fidelity, provisional `qrkd_arxiv_v1_text` (S01), with explicit starter interleaved grouping from `qrkd.numerics.angle_sums` |

Use true Huber with positive delta by default for RKD and kernel alignment.
Squared means the squared residual without a factor of 1/2. RKD defaults use
delta 1, and the S08 comparison uses squared loss with every ordered pair and
all diagonals. A Gram-row relation can be asymmetric, depends on the other batch
rows, and carries no PSD claim. Trig-r1 requires each side's feature width to
be a positive multiple of the configured qubit count. Its scope is one full
fidelity repetition. The circuit and data conventions for source reproduction
remain subject to the source audit.

## Alignment, reductions and coefficients

The caller aligns prediction rows and removes padding from feature rows before
selecting tuples. The token/class mask is boolean, shares the logits' leading
shape, and excludes rows from both the sum and count. Causal shifts, if applicable,
are applied upstream. An all-false prediction mask returns differentiable zero.
Teacher and student use the same tuple order and row identities. Their feature
widths may differ. Kernel rows are a multiset of ordered pairs, optionally
including self-pairs. RKD tuple identities must be distinct within each tuple.
Repeated tuple rows and reversed orientations retain their multiplicities.
For Gram-row, all supplied feature rows are the normalization context, even if
a particular row has no selected pairs.

Nonnegative finite fixed relation weights are optional. For each selected set,
the reduction is sum(weight times term)/sum(weight); no-weight means arithmetic
mean. Empty sets or all-zero weights give differentiable zero loss. RKD-D uses
the same pair weights in both normalization means and the final loss, keeping
the student normalization derivative live. Distinct identities can have
identical representations; their distance contributes zero including to the
mean. Zero Euclidean edges have PyTorch's zero subgradient. All-collapsed
distances return zero with zero student derivative. Undefined normalized
vectors at exact zero use value and local derivative zero. These degenerate
conventions are tested directly, apart from the nondegenerate finite
differences. In particular, a zero edge's other endpoint does not acquire a
spurious enormous gradient from an epsilon denominator.

The objective is the sum of separate scalar terms multiplied once by the
configured task, output_kd, rkd_distance, rkd_angle and relation coefficients.
Temperature scaling T² belongs inside output_kd. Its effective multiplier on
the unscaled KL is coefficient[output_kd] times T². Missing coefficients are
zero and zero-weight terms are omitted. The configuration is a correctness
fixture with deliberately unequal multipliers, not a tuning recommendation.
The resolved raw-KL multiplier is recorded alongside the computed terms.

## Prespecified verification

Run `python tests/test_baselines.py --evidence-dir <unique-artifact-directory>`
with CPU PyTorch. The code/fixture commit precedes this run. The independent
reference uses scalar Python arithmetic and the repository's small dense state
oracle for trig-r1. Check all family values and student input VJPs against
elementwise independent central differences (step 1e-6). Check kernel
symmetry and PSD for symmetric PSD families, correspondence after common
feature-row permutations, repeated tuples, diagonals where allowed, unequal
feature widths, fixed teacher and weights, masked out-of-range labels and
saturated logits, empty and degenerate inputs, a detached-gradient negative
control, and one controlled SGD update from shared inputs and explicit
coefficients.

Tolerance for forward values, algebraic invariants and analytic coefficient
checks is 1e-11 absolute and relative in float64, allowing operation rounding
and dense summation. Finite-difference and optimizer-update checks use 2e-7
absolute and relative tolerance for 1e-6 step in moderate-scale fixtures away
from nonsmooth branches. Float32 saturated-logit checks use 1e-5 absolute and
relative tolerance. These are deterministic comparisons without a sampling
interval. Record all executed assertions, maximum measured errors, environment
and hashes. Acceptance requires passing checks under these tolerances; any
failed run remains in its original unique evidence directory.

## Limits

This protocol does not fit any baseline, estimate training effects or measure
throughput. It does not establish source reproduction, approximation
equivalence, or a terminal answer to C01 or C02. BASE-002 must compare methods on
a development selection protocol with matched tuning effort and measured costs.
