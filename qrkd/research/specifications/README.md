# Method identities

The initial JSON specifications are provisional readings of primary text. They
contain unresolved fields deliberately. They are not a claim that an original
implementation has been obtained or that any reported experiment has been
reproduced.

Before experiments, convert each used interpretation into a fully specified,
versioned method with actual source hashes, application order, input indexing,
feature/pair semantics, state preparation, measurements, discrepancy function,
loss reductions, and effective weights.

Recommended identity prefixes:

* qrkd_arxiv_v1 — faithful to that frozen source interpretation.
* qrkd_openreview_revision — faithful to an identified revised source.
* third_party_merlin — the pinned independent implementation and its deviations.
* qrkd_extension — a deliberate new encoding, objective, or architecture.
* diagnostic — a mathematical or synthetic known-answer test.

The mathematical kernel specification is independent of the execution backend.
Analytic, dense, MPS, and hardware backends can evaluate the same specification;
different circuit encodings cannot silently share the same kernel identity.
