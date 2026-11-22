# Reproduction findings

2026-11-21 · SRC-001-S1 · A01 · awaiting independent review.

The original and indexed revised papers differ in their fidelity circuit and in 52 of 192 comparable main-table fields. All 56 language projected-kernel fields match. Four arithmetic identities conflict with the source numbers even after rounding. Revised ablation prose conflicts with its own appendix coefficients. See the [dated task report](reports/SRC-001_S1.md), [assumptions and full discrepancy map](../../research/specifications/source_audit/SRC-001-S1.md) and [run manifest](../../research/evidence/SRC-001-S1.json).

The arXiv v1 PDF/HTML and third-party source bytes have independent hashes. OpenReview revision metadata and complete PDF bytes remain unavailable. The published tables report training results; the reproduction branch has performed a documentary audit.

## SPEC-001-S1 · 2026-11-22 UTC

At teacher/student widths 768/384, 12 of 24,576 shared row numbers have matching physical batch, token and chunk IDs under literal 32-coordinate flattening. Explicit token and image-group keys recover the declared identity after reordering, masking and width changes in the tested campaign variants. The signed student directional derivative differed from central differences by 1.36e−12. The historical pairing remains unresolved. [Report](reports/SPEC-001_S1.md) · [Provenance](../../research/evidence/SPEC-001-S1.json)

## THEORY-001-T1 · B05 · 2026-11-22 UTC

Exact within-model fidelity matrices can agree on a two-point population while the same-input feature MSE is 2, prediction MSE is 1 under a common 1-Lipschitz head, and both cross fidelities are zero. Complete matrices identify sampled kernel-span geometry up to isometry. Additional conditions for shared anchors, readout invariance and coverage are explicit. [Audit](theory001/AUDIT.md) · [Task report](reports/THEORY-001_T1.md)
