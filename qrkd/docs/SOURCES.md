# Source map and reading plan

The machine-readable catalogue is research/sources.json. Entries are source
locators, not downloaded snapshots or verified experimental results. SRC-001
must retrieve available primary material, record actual versions and access
dates, hash the bytes when materialized, and preserve unresolved differences.

Use primary sources for technical claims. Source statements, implementation
observations, the agents' derivations, and executed results must remain
distinguishable in reports.

## QRKD and implementations

### S01 — Original arXiv version

Liu et al., **Quantum Relational Knowledge Distillation**:

https://arxiv.org/html/2508.13054v1

Read the method, exact written feature-map equation, experiment tables,
hyperparameters, and appendices on feature sampling and classical kernels.
The main implementation questions include operation order, feature indexing,
teacher/student correspondence, and effective ablation coefficients.

The arXiv v1 circuit and tables must not be combined with a later revision.
The provisional text specification is
research/specifications/qrkd_arxiv_v1.json.

### S02 — Revised OpenReview version

https://openreview.net/pdf/bc5f6bd8a38eff58202267a3b25945d11244ef43.pdf

The indexed revision describes repeated encoding/entangling blocks and
different fidelity-kernel table values. Some surrounding prose can retain older
numbers. Obtain the exact revision when available and cite equations and tables
with their version.

The opaque PDF path is a locator; do not treat its characters as an independently
computed checksum. The provisional text specification is
research/specifications/qrkd_openreview_revision.json.

### S03 — Proceedings record

https://proceedings.mlr.press/v322/liu26b.html

Use this record for bibliographic identity and links. If a linked asset is
unavailable, record the failure and use another identified primary version.
Do not reconstruct missing content from a secondary abstract.

### S04–S05 — Public third-party reproduction

README:

https://github.com/merlinquantum/reproduced_papers/blob/main/papers/QRKD/README.md

Loss code:

https://github.com/merlinquantum/reproduced_papers/blob/main/papers/QRKD/lib/losses.py

This is a separate implementation to audit, not verified author code. The
previously inspected README focuses on MNIST/CIFAR-10 and names normalized
classical fidelity, MerLin, and Qiskit ZZFeatureMap backends. These are not
automatically the same mathematical map as the QRKD paper.

A previous static inspection observed student-feature detachment in the MerLin
and Qiskit branches. SRC-002 must pin the actual commit, recheck the code, and
run an isolated gradient-liveness experiment. Preserve the distinction between
a source observation and a demonstrated training effect.

Also inspect feature-width truncation, feature extraction location, effective
loss multipliers, whether quantum-only configurations enter the distillation
path, and distance normalization. Treat each as a question to investigate.

An author-maintained implementation has not been verified in this starter.
That statement does not assert that none exists.

## Classical distillation foundations

### S06 — Output distillation

Hinton, Vinyals, and Dean, **Distilling the Knowledge in a Neural Network**:

https://arxiv.org/abs/1503.02531

Purpose: standard soft-target KD, temperature conventions, and the strongest
basic baseline to tune.

### S07 — Relational distillation

Park, Kim, Lu, and Cho, **Relational Knowledge Distillation**, CVPR 2019:

https://openaccess.thecvf.com/content_CVPR_2019/papers/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.pdf

Purpose: distance and angle relations, their normalization, and fair
implementation of the classical reference.

### S08 — Similarity-preserving distillation

Tung and Mori, **Similarity-Preserving Knowledge Distillation**, ICCV 2019:

https://openaccess.thecvf.com/content_ICCV_2019/papers/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.pdf

Purpose: classical pairwise/Gram alignment. This is a necessary conceptual
control when interpreting the novelty of using a different similarity function.

## Quantum kernels and learning

### S09 — Feature Hilbert spaces

Schuld and Killoran, **Quantum machine learning in feature Hilbert spaces**:

https://arxiv.org/abs/1803.07128

Purpose: quantum encodings as feature maps, kernel interpretation, and the
difference between defining a large representation and proving a useful
computational advantage.

### S10 — Quantum feature-space kernel estimation

Havlicek et al., **Supervised learning with quantum enhanced feature spaces**:

https://arxiv.org/abs/1804.11326

Purpose: concrete feature-map and overlap-estimation constructions. Use the
specified assumptions rather than extrapolating all results to all encodings.

### S11 — Data and learning advantage

Huang et al., **Power of data in quantum machine learning**:

https://arxiv.org/abs/2011.01938

Purpose: why a difficult quantum computation need not imply a difficult
prediction problem when classical learners receive data; projected kernels.

### S12 — Concentration

Thanasilp, Wang, Cerezo, and Holmes,
**Exponential concentration in quantum kernel methods**:

https://arxiv.org/abs/2208.11060

Purpose: measurement and concentration failure modes under stated conditions.
A candidate may become harder to contract while becoming less informative or
harder to estimate usefully.

### S13 — Inductive bias

Kübler, Buchholz, and Schölkopf, **The Inductive Bias of Quantum Kernels**:

https://arxiv.org/abs/2106.03747

Purpose: task alignment, function classes, generalization, and why feature-space
dimension alone is not evidence of advantage.

## Simulation and derivatives

### S14 — Limited entanglement and MPS simulation

Vidal, **Efficient classical simulation of slightly entangled quantum
computations**:

https://arxiv.org/abs/quant-ph/0301063

Purpose: foundational simulation principle. The specific bound proposed for the
written QRKD staircase is a separate derivation to verify in TN-002, not a
theorem quoted from this paper.

### S15 — Quantum hardware gradients

Schuld et al., **Evaluating analytic gradients on quantum hardware**:

https://arxiv.org/abs/1811.11184

Purpose: derivative rules and their conditions. Count repeated parameter
occurrences and the measurements required by the actual gradient strategy.

## Updating the literature

The reproduction worker may discover additional primary work on relevant
classical approximations, kernel trainability, concentration, or distillation.
Create a new source record with the exact result, assumptions, relevance, and
what experiment or derivation it changes.

Avoid endless literature collection. Each addition should resolve a question,
strengthen a baseline, supply a reusable implementation, or justify a new
bounded experiment. A secondary summary can point to primary material but
cannot silently become the evidence for a technical claim.

Do not copy long papers into reports. Cite the source and summarize the
particular result needed for the argument.
