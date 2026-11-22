# Tensor-network workstream findings

On 2026-11-22 UTC, run BASE-001-TN-001 produced six independent binary64 pair-value and input-VJP fixtures. An explicit tensor-product expansion checked the grouped trigonometric product at ordinary features and under a group-sum-preserving perturbation. Row-normalized Gram depends on feature rows absent from all selected pairs. The full tensor of expected derivatives is available to the BASE-001 reviewer. This is a development check with no producer comparison or study of training. [Derivation and results](reports/BASE-001_TN-001.md) · [Expected arrays](base001/metrics.json) · [Run manifest](base001/manifest.json)

## TN-001 · 2026-11-22 UTC

The written one-block and two-block encoders compress d coordinates to n angle sums modulo 2π. Their fidelity expressions differ because an interior entangler remains for two blocks. The one-block first-wire representative projection has a separate two-feature formula. B01 and B02 await separate independent decisions. [Proof](tn001/proof.md) · [Report](reports/TN-001_T1.md)

## TN-002 · 2026-11-22 UTC

For the specified open line the minimal bond at cut k is at most 2^min(r,k,n−k). The allowance of one crossing CNOT per cut and repetition is essential. Exact rational ranks and independent dense SVD agree at all 192 measured cuts. A six-wire tied-angle depth-three instance has central rank eight. B03 still requires separate MPS validation and width scaling. [Proof](tn002/proof.md) · [Report](reports/TN-002_T1.md)

## REF-001 · 2026-11-22 UTC

The live dense reference covers the three specified kernels. Independent directional derivatives and controlled student updates agreed in the bounded CPU fixtures. The first-wire projected diagonal follows purity. All three deliberately detached student variants failed the liveness check. [Report](reports/REF-001_R1.md) · [Numerical metrics](ref001/results.json)

## TN-003 · 2026-11-22 UTC

The implemented MPS contracts the full or shortened written state with no truncation, numerical rank decision or SVD differentiation. Dense/MPS derivatives and actual model updates agreed in all predeclared cases. Fixed-depth global fidelity ran to 96 sites with maximal overlap-branch bonds one and two for r=1 and r=2. The corresponding full-state bonds obey the separately proved bound. [Report](reports/TN-003_M1.md) · [Algorithm](tn003/algorithm.md)
