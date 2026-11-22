# Scientific programme

## Mission and scope

Determine which QRKD constructions improve the quality or cost of training a
classical student beyond the strongest tested classical alternatives, and
identify the regimes in which quantum computation would be necessary or useful.
The programme does not presuppose a positive quantum result.

The core catalogue contains 30 questions, A01–F05. It is deliberately broad
enough to support extensive parallel research and bounded enough to reach an
honest completion state. A general proof that no quantum advantage is possible
for all learning problems is outside scope.

There are three enduring tracks:

* **Faithful reproduction:** reproduce a named source version and document every
  ambiguity or deviation.
* **Classical explanation:** simplify or simulate the same mathematics, identify
  useful classical features, and test alternative explanations of any gain.
* **Extensions:** change the encoding, observables, objective, or training
  architecture under a new method identifier.

Keep these identities distinct in code, configurations, tables, and reports.
An improvement to an ambiguous implementation is a useful extension or repaired
interpretation; it must not silently become a faithful reproduction.

## Five claims requiring different evidence

| Claim | Evidence |
| --- | --- |
| QRKD improves student learning | Controlled held-out performance with uncertainty and fair tuning |
| A quantum-derived similarity is useful | Strong classical-kernel and regularization controls |
| The relevant computation is classically difficult | Structure-aware exact and approximate challenges at specified value/gradient tolerances; theoretical claims require explicit assumptions |
| Quantum hardware provides practical advantage | End-to-end measurements including encoding, gradients, shots, communication, and classical training |
| An asymptotic advantage exists | A theorem for a precisely defined family, access model, accuracy requirement, and resource model |

Finite failed baseline searches cannot establish a lower bound against all
classical algorithms. A verified efficient exact algorithm can establish
tractability for the particular family it covers.

The resources of interest include wall time, CPU/GPU work, peak memory, QPU
circuits and shots, communication, energy if measured, and monetary costs when
well defined. Report these separately if no justified exchange rate exists.

## Mathematical objects

For a batch of inputs, the teacher and student produce hidden features
\(h_i^T\) and \(h_i^S\). A quantum feature map is

\[
|\phi(h)\rangle = U(h)|0\rangle^{\otimes n}.
\]

A pure-state fidelity kernel is

\[
k(h_i,h_j)=|\langle\phi(h_i)|\phi(h_j)\rangle|^2.
\]

Relational alignment compares teacher–teacher relationships with
student–student relationships:

\[
K^T_{ij}=k(h_i^T,h_j^T),\qquad
K^S_{ij}=k(h_i^S,h_j^S).
\]

The illustrative squared loss is

\[
\mathcal L_q=\frac{1}{|\mathcal P|}
\sum_{(i,j)\in\mathcal P}(K^S_{ij}-K^T_{ij})^2.
\]

The source QRKD loss uses a Huber discrepancy; that choice is part of each
frozen source specification. Squared loss is a distinct diagnostic or variant.
Task supervision, output distillation, and classical distance/angle losses
must have explicit effective coefficients. Do not accidentally multiply
configuration weights twice.

Matching relations does not directly maximize teacher–student state fidelity.
It also does not by itself fix absolute feature coordinates or guarantee correct
outputs on unseen inputs. THEORY-001 must audit the applicable implications.

## Track A: faithful reproduction

### Version and implementation audit

Start from source locators in sources.json. Materialize public primary sources
when permitted and hash the actual bytes. The revised OpenReview PDF locator
contains an opaque identifier; it is not an independently verified SHA-256 hash.
Do not invent source checksums or dates.

For every evaluated version, record the circuit, feature tensor shapes, reshape
and sampling semantics, gates, number of repetitions, measurements, losses,
effective weights, models, data, optimizer, initialization, and evaluation.

The arXiv v1 and indexed revised OpenReview versions differ. Nearby prose in a
revision may repeat older table values. Report the precise equation/table used
and retain contradictions.

The public MerLin reproduction is an independent implementation, not verified
author code. Its README scopes it to vision and describes kernels different
from the paper's written Ry/CNOT map. A previous static inspection found detached
student features in two backend paths. SRC-002 must recheck the current pinned
version and produce focused execution evidence before relying on that finding.
Do not infer that the original authors' code has the same issue.

### Correspondence

The pair indices on the teacher and student sides must refer to declared
corresponding objects. A row might be a sequence, token, pooled state, or feature
chunk. These choices are not interchangeable.

Specify all dimension adapters. Taking the first minimum-width coordinates of
unequal hidden vectors is a substantive modelling choice and a potential
coordinate-order confound. A learned adapter can absorb alignment without
improving deployable student representations; test that possibility.

### Language evaluation

Use total negative log-likelihood divided by the total number of valid
predictions, then exponentiate. Audit token shifting, masks, packing, document
boundaries, tokenizer identity, special tokens, duplicate documents, and leakage.
Keep the paper's reported metric available for reproduction while also exposing
valid per-dataset NLL and perplexity.

## Track B: classical explanation of the written encoding

### Algebraic leads to verify

Consecutive same-axis rotations combine:

\[
R_y(a)R_y(b)=R_y(a+b).
\]

A common final unitary cancels from a fidelity overlap:

\[
\langle\psi_i|E^\dagger E|\psi_j\rangle
=\langle\psi_i|\psi_j\rangle.
\]

For the one-repetition written map, these identities suggest an explicit
product-of-cosines kernel using per-qubit angle sums. For the revised map with
multiple encoding/entangling repetitions, an internal entangler can remain.
Do not apply the complete product-kernel simplification indiscriminately.

Test invariance under feature perturbations preserving the predicted angle
sums. This reveals the information actually retained by the encoding, rather
than inferring capacity from Hilbert-space dimension.

### Conditional MPS bound

Consider exactly the specified family

\[
U(h)=[E R(h)]^r,\qquad
E=\prod_{q=1}^{n-1}\operatorname{CNOT}_{q,q+1},
\]

starting from a product state, with only local rotations in \(R\).
Across each spatial cut, one CNOT crosses per repetition. A crossing CNOT has
operator Schmidt rank two, so the state Schmidt rank is bounded by \(2^r\).
This predicts an exact MPS bond bound \(\chi\le2^r\), including \(\chi\le4\)
for two repetitions.

This is a mathematical lead about the written topology. TN-002 and REV-001
must independently verify assumptions and proof; TN-003 and TN-004 validate
implementation and derivatives. It is not a statement that uninspected author
code uses exactly that topology, nor a result for arbitrary QRKD encodings.

If verified, width-only scaling at fixed repetitions cannot establish
intractability for this family. Studying its useful inductive bias remains
worthwhile.

### Same kernel, different backend

Compare analytic, dense, MPS, and general-contraction implementations of the
same function before comparing different kernels. Dense simulation is an oracle
for small instances, not the default classical competitor at every width.
Exploit simplifications, contraction order, batching, and caching available
to a competent classical implementation.

## Track C: learning utility and causal controls

The baseline set must include task-only training, output KD, distance/angle
RKD, feature/Gram matching, linear/cosine/RBF/polynomial similarities, and
encoding-derived trigonometric kernels. Add random features, Nyström, learned
classical maps, and other justified controls as the campaign scales.

Equal parameter count is not equal training cost. Register both equal-training
and equal-compute comparisons when they answer different questions. Baseline
tuning effort is part of the resource ledger.

Test whether teacher relationships matter using teacher-index permutations,
constant/collapsed targets, random targets preserving relevant statistics,
and matched classical-noise regularization. A benefit surviving broken semantic
correspondence may be generic regularization.

Study layers, pooling, normalization, pair counts, adapters, and loss weights
as distinct axes. Start with factorized screening; avoid a giant Cartesian
product whose attribution is impossible.

## Track D: approximation sufficient for learning

Measure kernel-value error, input-gradient error, and final student-quality
change separately. None is a substitute for the others.

Useful diagnostics include:

* Absolute and relative kernel errors, with robust treatment near zero.
* Gradient norm error and cosine similarity.
* One-step optimizer-update agreement.
* Short training-trajectory divergence.
* Final held-out NLL/accuracy with uncertainty.
* Cost of generating targets, fitting surrogates, refreshing them, and reusing
  them across tasks.

Student features move during training. Fit approximations only on allowed
development examples/checkpoints and evaluate on later or independent
trajectories. Future-checkpoint leakage can make a poor online surrogate look
excellent.

For truncated tensor networks, declare the differentiation rule through
truncation. Singular-value degeneracies and changing retained ranks can make
derivative comparisons subtle. A small forward error does not certify a good
training gradient.

A strong possible result is that a cheap classical approximation preserves
student quality without faithfully reproducing every kernel entry. That
directly challenges a practical hardware-necessity claim.

## Track E: new constructions

Each extension gets an immutable method ID and a parent/version relationship.
Candidate families include noncommuting reuploading, depth and connectivity
changes, task-informed feature assignments, projected observables, classical
student objectives with quantum teacher targets, and target reuse.

For every candidate, test together:

1. Useful task-related learning signal.
2. Resistance to appropriate exact and approximate classical methods.
3. Feasible estimation and derivative resources.

Hard-to-contract but uninformative circuits are not a success. Easy-to-compute
but useful quantum-derived kernels are a valid learning result. Neither label
should be hidden to make a stronger story.

Synthetic tasks are useful positive/negative controls. Quantum-generated labels
or examples must have explicit oracle/data-generation costs and equal
information access for the classical competitor. A synthetic separation is
not evidence of advantage on natural language.

Teacher-side-only quantum targets are a distinct training architecture. Verify
the classical student gradient and account for target sampling, caching,
generation, invalidation, and amortization.

## Track F: resources and hardware

Instrument the entire training step: preprocessing, teacher/student network
passes, state preparation, relation pairs, measurement shots, gradient
evaluations, parameter occurrences, transfer, batching, compilation,
mitigation, and synchronization.

The simple two-evaluation parameter-shift rule cannot be blindly applied to a
classical input reused in several gates. Account for all occurrences or use an
independently justified generalized derivative rule.

Report four evidence classes separately: ideal simulation, finite-shot
simulation, noise-model simulation, and physical hardware. Future-device
forecasts are a fifth class and never become hardware measurements.

A target-quality frontier compares methods reaching the same declared student
quality. Include cold-start and amortized scenarios, failed runs, timeouts, and
uncertain hardware assumptions. A timeout is a censored resource observation,
not proof of computational hardness.

Physical hardware work requires actual authorized resources. If none are
allocated, complete the analytic/noise/forecast questions that are feasible and
keep F05 explicitly blocked.

## Scaling and campaign decisions

Scale width, repetitions, connectivity, model size, compression ratio, data,
pair count, approximation tolerance, and independent replication separately.
The default ladder is:

1. Analytical and small dense references.
2. Reusable real-feature banks across checkpoints.
3. Controlled small-model training and reproduction.
4. Larger models and held-out transfer.
5. Hardware experiments or clearly conditional forecasts.

Advance when the next level resolves a concrete uncertainty. Close a branch
when a proof settles its scope, controls explain its benefit, evidence rules out
a practically meaningful effect at the declared resolution, or resources are
unavailable. Archive the boundaries of the conclusion.

The coordinator can launch many child experiments once their inputs and
protocols are fixed. The unit of progress is a question answered with evidence,
not a count of generated hypotheses, commits, or reports.
