# Evaluation and acceptance

This document defines scientific standards. The coordinator supplies current
resource allocations and operational state. Neither a worker nor a report
editor may silently change acceptance criteria after seeing a result.

## Evidence levels

Use these labels consistently:

| Level | Meaning |
| --- | --- |
| Proposal | A hypothesis or unexecuted design |
| Static observation | A source/code inspection; no execution is implied |
| Analytical result | A derivation with explicit assumptions and independent review status |
| Numerical check | Executed reference checks under recorded inputs and precision |
| Exploratory experiment | Used to choose or refine a candidate |
| Confirmatory experiment | Frozen method/protocol evaluated on reserved data or independent repetitions |
| Hardware measurement | Actual physical-device execution, with job identity and conditions |
| Conditional forecast | A projection under named hardware/resource assumptions |

Do not promote one level by rewriting its prose. In particular, a numerical
scaling curve is not a complexity lower bound, a noise simulation is not a
physical measurement, and a source-code audit is not a successful reproduction.

## Numerical correctness

Before a backend enters expensive training, verify the mathematical object it
claims to evaluate. The minimum suite includes:

* Analytic one-qubit Ry fidelity and derivatives.
* Reproducible nontrivial multi-qubit reference cases.
* Kernel symmetry, appropriate ranges, and positive semidefiniteness where the
  exact mathematical construction warrants it.
* Pure-state fidelity diagonal equal to one.
* Projected Hilbert–Schmidt diagonal equal to reduced-state purity; do not force
  all projected kernels to have unit diagonal.
* Teacher/student pair-index correspondence under permutations, padding, and
  unequal representation widths.
* Independent directional derivatives for student inputs.
* A deliberately detached-gradient implementation that the checks reject.
* A controlled optimizer-step comparison when a loss weight is enabled.
* Gate-ordering, common-unitary cancellation, and encoding-invariance cases.

Choose numerical tolerances from dtype, reference accuracy, accumulated
operations, and conditioning. Record them in the protocol before comparisons.
A worker cannot loosen a tolerance simply to obtain a passing report. A
justified revised tolerance creates a new protocol version and preserves the
old result.

For stochastic estimators, use a statistical agreement test with enough
independent measurements. Do not demand deterministic equality from shot noise
or excuse a systematic bias as random noise.

### Gradient liveness

Isolate the quantum relationship loss on deliberately mismatched features.
Check that the intended student parameters receive a finite, nonzero gradient
at a nonstationary test point. Keep the teacher frozen. Compare derivatives
using a separate method and verify the resulting update.

Nonzero gradients alone are insufficient: a wrong function can differentiate
correctly. Conversely, one zero-gradient sample can be a legitimate stationary
point. Test several known nonstationary cases.

When an input parameter appears in several gates, account for every occurrence.
Hardware derivative estimates must count their circuit evaluations and shots.
If a backend returns detached results without a custom derivative, mark it as
forward-only and exclude it from ordinary gradient-based student training.

### Tensor-network approximation

Record topology, contraction order, actual bond dimensions, truncation
criterion, discarded weights, normalization, precision, and derivative policy.
Compare values and derivatives separately. Near rank changes or degenerate
singular values, explain limitations of the derivative reference.

Do not compare truncated and exact simulations without labeling the
approximation. Small wavefunction error is a useful diagnostic but is not, on
its own, a bound on training-gradient or final-task error.

## Language evaluation

For valid predicted tokens \(t\), aggregate:

\[
\mathrm{NLL}=-\frac{\sum_t \log p(y_t\mid x_{<t})}{N_{\rm valid}},
\qquad \mathrm{PPL}=\exp(\mathrm{NLL}).
\]

The denominator excludes masked predictions. Sum token losses and counts
before exponentiation; do not casually average batch perplexities.

Version the following:

* Corpus and split construction, deduplication checks, and document boundaries.
* Tokenizer, vocabulary, special-token handling, and tokenizer revision.
* Context length, packing, stride, and which predictions count.
* Padding and attention masks; next-token shift exactly once.
* Teacher/student checkpoint identity and initialization.
* Evaluation mode, precision, and deterministic settings where relevant.

Known-answer tests must catch an off-by-one shift, inclusion of padding, wrong
valid-token weighting, and inappropriate context leakage. Unusually favorable
perplexity is a reason to audit these choices, not proof of an error.

Use per-dataset NLL/PPL as primary interpretable outputs. A teacher-normalized
aggregate may be included for source reproduction, with its formula stated.
Do not let an aggregate hide a dataset where the method fails.

## Comparison fairness

Define the comparison before running confirmation:

1. Same teacher checkpoint and accessible teacher information.
2. Same student architecture and initial weights when testing a training method.
3. Matched training examples/order and paired random seeds where feasible.
4. Explicit optimization schedule and stopping criterion.
5. Equal-trial or equal-compute tuning allowance, depending on the question.
6. Same evaluation data and scoring protocol.
7. Complete resource accounting for each method.

A method comparison can intentionally vary architecture or training cost, but
the varied quantities must be part of its declared tradeoff. A baseline with
poor defaults is not a credible opponent.

Record all candidate configurations, failed runs, early stops, and selection
rules. The best run from a large search cannot be compared with one untuned
baseline seed as though the methods had equal opportunity.

## Exploration and confirmation

Development data can guide candidate selection, bandwidths, loss coefficients,
encoding design, and approximation tolerances. Confirmation data evaluates
frozen choices.

Before confirmation, commit a protocol containing candidate IDs, baseline IDs,
metrics, seed/replication plan, practical-effect threshold, and analysis rules.
The independent reviewer checks the protocol. The reporter can explain
confirmation results but must not feed them into an unchanged exploratory
selection loop.

If the design changes after confirmation results are inspected, create a new
method/protocol and obtain genuinely new confirmation evidence or explicitly
label the result exploratory. Reusing the same holdout indefinitely converts it
into development data.

Organizational separation between chats helps but is not a security boundary.
Where feasible, keep final-test access outside ordinary exploration workers.
Do not claim a protected holdout merely because a prompt says not to read it.

## Statistics and practical meaning

Use paired seeds and data order where practical. The number of tokens in an
evaluation corpus does not replace independent training repetitions. Report
variation across training runs and, separately if relevant, sampling
uncertainty over evaluation examples.

Determine replication from pilot variance, the smallest practically meaningful
effect, and the available resource allocation. A few seeds may support only an
exploratory result. There is no universal seed count that certifies a tiny gain.

Use a fixed replication plan or a valid prespecified sequential procedure.
Repeatedly inspecting ordinary p-values and stopping at the first favorable
result is invalid. Report intervals and effect sizes; overlapping individual
confidence intervals are not themselves a paired hypothesis test.

Account for the selection of winners from many candidates. Keep all attempted
families visible and use independent confirmation for the selected set.
State whether intervals concern a single comparison or a simultaneous family.

An inconclusive answer must state the experimental resolution. It cannot mean
that required evidence was never collected. Resource-blocked and
specification-blocked remain distinct states.

## Approximation evaluation

For each approximation, measure:

1. Forward kernel error on allowed fit data and held-out examples.
2. Input-gradient norm and direction error.
3. One-step optimizer-update difference.
4. Short-trajectory behavior.
5. Full student quality for selected settings.
6. Target-generation, fit, refresh, inference, and reuse costs.

Keep training-trajectory checkpoints separate between fitting and validation.
Evaluate stale and refreshed surrogates. Count the quantum or exact-classical
oracle calls used to build a surrogate. Include both cold-start cost and
amortized cost over a stated number of downstream runs.

## Resource measurements

Synchronize asynchronous accelerators when measuring relevant elapsed times.
Record hardware type, software versions, precision, batch size, warmup,
compilation, caching, and peak-memory methodology. Report cold and warm cases
when they differ materially.

Account for teacher/student model work, relation preparation, feature adapters,
kernel pairs, input derivatives, sampling, device transfers, compilation,
mitigation, queue/communication overhead where measured, and checkpointing.
Do not compare only the favorable inner kernel operation.

A run that times out or exhausts memory remains in the result set as censored or
failed under a specified allocation. It does not prove that no better classical
algorithm exists.

For physical hardware, retain job IDs, device/calibration identity, transpiled
circuits, executed shots, measurement procedures, mitigation settings, and
downstream learning evidence. Measuring one circuit component does not
establish end-to-end training advantage.

## Claim acceptance

The reviewer may accept a claim only when:

* The question, source version, assumptions, and tested regime are explicit.
* Required correctness checks pass or limitations narrow the claim.
* Evidence can be traced to executed runs or a reviewed proof.
* Statistical and resource comparisons match the stated question.
* The strongest tested alternative explanations are addressed.
* The conclusion does not exceed the evidence.

Canonical question outcomes are supported, negative, inconclusive, or blocked,
with open used before adjudication. Supported/negative/inconclusive can close a
question only with scoped evidence and independent review. Blocked cannot.

The reporter must preserve these distinctions. It should report a correction
when evidence changes, retain previous snapshots, and describe what changed
the conclusion.
