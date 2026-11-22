# W2 PETE context-mixer CPU screen

Frozen before computing candidate or control scores. Parent comparison is W2-YCZ-R1-PRE. This is a fitting-only Track E language experiment, seed 104729, six previously examined training articles. No optimizer updates or GPU run are part of this protocol.

## Inputs and methods

Use physical window zero of B4 indices 10, 34, 52, 73, 94 and 115. Each endpoint at 63, 84, 105 or 126 takes that position and its two immediately preceding positions, oldest first. Verify the published document, offsets, token IDs and target-mask enrollment. Prefer the original full hidden tensors. If necessary replay the frozen models in eval mode on the identical input window and check both roles' endpoints against the signed rows (maximum absolute difference divided by max(1, maximum absolute reference) <= 1e-4; reproduce each row-L2 R1 rank). Never treat sampled endpoints 21 positions apart as consecutive. Use the existing six T=2 full-vocabulary teacher JS divergences in lexicographic unordered pair order for each window.

- Current QRKD comparator: four-wire global row-L2 R1 on the latest position, using the parent protocol's 32 contiguous means, unit L2 normalization, cyclic four-angle sums and product of squared half-angle cosines. Also reproduce the archived raw R1 ranks for context.
- PETE: use the normalized 32 contiguous means at each position and add the first 16 coordinates to the last 16 to obtain 16 angles. Use PETE midqwest ansatz 14, four qubits, one layer. Use the synthetic wiring check's frozen weights (0.2, 0.3i, 0.5) and cubic coefficients (0.1, 0.5, 0.25, 0.15). Normalize the output state of the polynomial mixture and use squared overlap. The common final unitary cancels.
- Matched classical pooling: use the identical three 16-angle vectors and identical complex positional weights, sum over positions, normalize the resulting complex vector, and take squared absolute inner product. Both context methods have zero fitted parameters. All kernels use distance 1 minus similarity. Use FP64/complex128 on CPU.

## Decision rule

Within each window compute Spearman's rho using the parent protocol's 1e-12 midrank tie handling. Average the six windows equally. To earn a GPU pilot recommendation, the mixer must beat **each** primary comparator by at least 0.05 in mean rho and strictly win at least four of six windows against each. Require all ranks defined, endpoint replay checks passing, finite nonzero student hidden gradients in all six native occurrence-weighted losses with detached teacher targets, and a central finite-difference check on each mixer loss (step 1e-5; error <= 1e-10 + 3e-5 times the absolute derivative). Use mean Huber with delta 1, weight .025, on occurrences 01,12,01,23. Log per-position norms and normalized directional derivatives. A failed gate ends this candidate. A pass recommends a separately registered pilot; CPU ranks alone do not establish a language-loss gain.

Retain inputs or reproducible replay provenance, source hashes, per-window distances, JS references, gradients, and the decision. Do not select alternative weights or endpoints after scoring. PETE is a read-only input.
