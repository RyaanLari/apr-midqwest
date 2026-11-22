# Independent review of TN-005 · 2026-11-22 UTC

I recommend accepting TN-005 for its registered CPU float64, first-order approximation. A fresh dense-state calculation reproduced the truncated observable and its input VJP. The backend also correctly rejects gradients at a Schmidt cutoff tie and at rank-deficient QR charts. The training consequence is limited to the diagnostic scalar steps in the producer and reproduction records. D01 and D02 still require feature-distribution and downstream student evidence. [Frozen review protocol](../tn005_review/PROTOCOL.md) · [Producer report](../../classical_baselines/reports/TN-005_TM1.md)

## Independent observables and gradients

The review used the S01 written ascending Ry/CNOT staircase for the first-wire Hilbert–Schmidt product, the same stated chronology under indexed S02 for two-block fidelity, and a separately named depth-three stress case. For each, a fresh four-row input bank supplied ordered, repeated, reversed and diagonal pairs with signed cotangents. The dense reference used Kronecker gate matrices and the leading eigenspace of the full left reduced density after each gated cut. A fourth-order five-point difference tested every feature derivative. The reference is limited to five wires. It shares neither the production MPS gauges nor its projector derivative. [Implementation](../tn005_review/verify.py)

| Observable | n | Restricted / exact bond budgets | Maximum value error across budgets | Maximum input VJP component error |
| --- | ---: | --- | ---: | ---: |
| Two-block fidelity | 4 | 1 / 2 | 7.78×10⁻¹⁶ | 3.61×10⁻¹¹ |
| First-wire projected product | 4 | 1 / 2 | 1.12×10⁻¹⁵ | 2.04×10⁻¹¹ |
| Three-block fidelity stress | 5 | 2 / 4 | 8.89×10⁻¹⁶ | 8.24×10⁻¹¹ |

The multi-block algorithm differentiates the approximated forward calculation on its supported smooth domain. This is a distinct question from approximation of the exact gradient. The producer's separate rank-one two-block witness illustrates the difference. Both fidelities were 1/8 at the anchor. The observed slopes were 3/16 under truncation and 3/8 on the exact route. The reproduction workstream's analytic calculation explains how zero discarded weight at the anchor can coexist with a lost first-order component. [Measurements](../tn005_review/review-data.json) · [Independent analytic witness](../../reproduction/tn005_check/AMENDMENT.md)

## Cutoff, orthogonality and gauge controls

I checked a rectangular local matrix with repeated retained singular values (2, 2), repeated discarded values (0.5, 0.5) and a left nullspace. A 64-node complex contour enclosing the retained squared eigenvalues provided the derivative of the projector. Writing R(z)=(zI−MMᵀ)⁻¹, its directional derivative is the contour integral of R(z)·d(MMᵀ)·R(z) divided by 2πi. Differentiating the subsequent normalization yielded every VJP component to 6.67×10⁻¹⁶ against the producer backend. The largest change under simultaneous orthogonal transformations of the input and cotangent, after transforming the result back, was 1.34×10⁻¹⁵. The producer uses only retained–discarded eigenvalue gaps. Degeneracy inside either group is therefore compatible with this local first-order calculation at a separated cutoff. [Contour and covariance checks](../tn005_review/review-data.json)

The inadmissible tangent control started at M=diag(2,2,0,0) with a perturbation only in its discarded row-and-column block. Every differentiable rank-two curve through that point has zero first-order component in that block. Normalized truncation produced zero derivative there. Attaching the untruncated normalized derivative would inject 1/√8 ≈ 0.353553, even with identical forward values. This tests a geometric constraint independently of singular-vector conventions. [Negative control](../tn005_review/review-data.json)

For the first-wire Bell example, offsets of −10⁻⁶ and +10⁻⁶ from π/2 gave rank-one values 1 and 0 with zero local slopes. The guard rejected both ±10⁻¹² and the central tie. The structurally exact route gave the expected derivative −sin(θ)/2, including −1/2 at the tie. In the supplemental end-to-end test, inserting an invertible nonorthogonal matrix and its inverse at an internal bond changed the reconstructed five-wire state by at most 1.12×10⁻¹⁶ and its input VJP by at most 4.45×10⁻¹⁶. The maximum left-isometry error was 4.45×10⁻¹⁶. [Public cutoff events](../tn005_review/review-data.json) · [Internal gauge measurements](../tn005_review/gauge.json)

I initially predicted that the all-zero six-wire example would first hit the right-canonicalization QR guard. The public forward rejected its gradient earlier, at the left QR guard in repetition zero. I retained that failed assertion and ran a separate corrected check. A partially zero input reached the right QR guard in repetition one. Both QR scores were zero, forward-only values were one, and the fully exact channel retained the derivative. These are backend chart restrictions. [Failed prediction](../tn005_review/gauge-original-failed.json) · [Amendment](../tn005_review/GAUGE_AMENDMENT.md)

## Width and resource limits

The public implementation stores MPS sites with physical dimension two. For bond B its local CNOT tensor has at most 4B² elements, and each local SVD/QR input has at most 2B rows and 2B columns. The implementation constructs dense local matrices and full local singular-vector bases. Each factorization takes O(B³) arithmetic and O(B²) matrix storage. For fixed repetition count, bank rows and pair occurrences, the number of gate updates and site contractions grows linearly with width. Extra memory includes the autograd tape, temporary local factors, and per-row conditioning records. The repeated row-by-row PyTorch implementation has appreciable overhead. [Production source](../../../src/qrkd/truncated_mps.py)

| Width | Logged factor operations, forward and reverse | Largest factor operand | Final MPS site bytes for two rows | Largest visible Torch tensor, elements |
| ---: | ---: | --- | ---: | ---: |
| 24 | 306 | 4×4 | 2,944 | 48 |
| 48 | 642 | 4×4 | 6,016 | 96 |
| 96 | 1,314 | 4×4 | 12,160 | 192 |

All three active cap-two depth-three calls returned finite gradients. Wide cases test the execution path and shapes. Accuracy comparisons against a dense physical-state oracle stop at five wires in this review. The dispatch trace sees Torch tensors and excludes allocations internal to LAPACK. The primary review process peaked at 425,725,952 bytes including runtimes, the dense verifier and the approximate path. The producer's logical final-site and factor-input memory fields have narrower definitions. [Shape traces and resource record](../tn005_review/review-data.json)

## Replay and handoff

Producer commit `5a9003a599b875edf05edf1c53cb7979340e7ee6`, corroborating witness `a0753d1c9c94eaa40c2e8c7a14fa87b7b2cc4236`. All five files in the three canonical raw directories matched their existing SHA-256 receipts, including the producer's initial pair-dtype preflight failure. Primary review run `TN-005-R1-20261122` used clean code `360ae78b070fc19494b2310fb5da3ee394d2fabc` on logical CPU 2, Torch 2.7.1+cu118 on CPU and NumPy 1.26.4. Its measured run section took 9.54 s. The failed and corrected internal-gauge supplements ran from `9f70485d11c92aa0855d524d42c98d8b7d6ac355` and `ebbf04f92ad43c5a3fa5b6ae233b73ece6779afd`. [Producer evidence](../../../research/evidence/TN-005-TM1.json) · [Structured task recommendation](../tn005_review/REVIEW.json)

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
& $py -s -B -X utf8 workstreams/tensor_networks/tn005_review/verify.py 'C:\Users\Ryaan\Desktop\qrkd' artifacts/TN-005-R1-replay
& $py -s -B -X utf8 workstreams/tensor_networks/tn005_review/internal_gauge.py artifacts/TN-005-R1G2-replay
```

The primary numerical claims passed independently. The producer's four scalar Huber/SGD iterates and the reproduction workstream's one-parameter step are controlled optimizer examples. Real student adaptation, accuracy under drift, an admissible error budget, and evidence for a complete downstream trajectory remain for the D01/D02 protocols.
