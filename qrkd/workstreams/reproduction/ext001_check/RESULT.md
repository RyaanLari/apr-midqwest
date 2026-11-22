# Independent EXT-001 registration check · 2026-11-22 UTC

Reviewed EXT-001-R1 and EXT-001-D1 as of `8fb105c3c2578a986c06ee40f6f318b623574879`. The registered kernels, matched four-wire factors and reference occurrence-shift counts pass the independent checks. The evidence is sufficient for **registration**. A downstream screen should freeze the measurement-efficiency comparison convention described below before observing candidate outcomes. No bank, label, optimizer, sampled measurements, or final holdout was used.

## Circuit and observable fingerprints

Three idle spectator controls reduce the four-wire open circuit exactly to two rotations on its last wire in each round. Give one example angles (A,B)=(π/4,0) there, and another (0,π/4). With identical per-wire angle sums the two-round YY fidelity is 1, while the two-round YZ fidelity is 1/2. With arbitrary nonzero A,B, expanding [Rz(B)Ry(A)]²|0⟩ gives amplitudes cos²(A/2)e^(−iB)−sin²(A/2) and sin(A)cos(B/2)e^(iB/2). The independent matrix calculation at (0.37,−0.49) agreed to 1.24e-16.

For the matched-sum YZ pair, the last wire is |+⟩ versus |0⟩ up to phase. Three identical spectator Bloch vectors give HS1=7/8. Two spectator edges contribute unit Z-parity products and the third contributes zero. The parity term is 5/6, so HS1ZZ=(7/8+5/6)/2=41/48. The HS1ZZ self-kernels are 11/12 and 1 under the same formula. As a control on what the readout retains, the orthogonal four-wire GHZ phase pair has global fidelity 0, HS1=1/2 and HS1ZZ=3/4. These last states are readout fixtures; this check does not claim the feature circuit prepares them for a registered input.

On normalized pure inputs all three fingerprints define positive semidefinite kernels. Full fidelity is an inner product of state projectors, HS1 averages one-wire density inner products, and the parity contribution is a constant plus a scaled dot product of a vector of Z-parity expectations. This accounts for the mixture weights and permits projected diagonals below one.

## Derivatives and reference resource counts

For the last wire versus |0⟩, take B=0 in both rounds and differentiate their tied A. The three kernels are cos²(A), (7+cos(2A))/8 and (41+7cos(2A))/48. At A=π/6 their analytic derivatives are −0.8660254, −0.2165064 and −0.2525907. Shifting each of the two occurrences separately by ±π/2 and summing reproduced all three to 3×10⁻¹⁶. Shifting both together gave zero to rounding. For a flat length-eight raw vector with just the final A channel nonzero, a derivative through the registry's RMS/tanh adapter agreed with central differences to 2.70e-10 (step 10⁻⁵). Other raw inputs can influence several angles through the common denominator, which requires the full adapter chain rule.

For B=24, P=276 unordered distinct pairs and G=2nr=16 rotations per row, each global student pair has one unshifted setting plus two shifts for each of G occurrences on each endpoint. Projected measurement needs three global bases per row with two unshifted blocks (residual and independent opposite endpoint) and two shifted blocks per occurrence. X, Y and Z settings each read every wire; neighboring ZZ uses the very same Z bitstrings. Reusing the data preserves within-shot and across-pair correlations. Treating those estimates as independent would misstate uncertainty.

| Reference schedule | Student settings/step | Cold teacher settings | Cold shots at 64 per setting | Ten-step amortized shots/step at 64 |
| --- | ---: | ---: | ---: | ---: |
| Global fidelity | 17940 | 276 | 1165824 | 1149926.4 |
| HS1 or HS1ZZ | 2448 | 72 | 161280 | 157132.8 |

Counts describe one modeled realization of a step. For a complete grid sweep one must also charge the tested grid points, three batches and 16 simulation replicates as applicable. Shot shares assume equal shots per setting in the given realization and identical frozen teacher/view/rows over the charged reuses. Regrouping, common gate cancellation, caching and batched scheduling can change actual costs. The counts specify neither the first qualifying shot-grid point nor a device time, monetary cost, achievable precision, device noise or end-to-end benefit. The finite-shot gradient test is particularly important for sampled products and Huber residuals. Independent sample blocks avoid certain product correlations; the measured nonlinear residual can still be biased.

## Single-factor and promotion review

All seven child rows change exactly one of axes, repetitions, edges, readout and layout from their respective in-registry parents on their common views. The YY anchor has new adapter assumptions; its paper-parent edge is not a single-factor test. The two eight-wire diagnostics jointly change width and input resolution and are excluded from promotion. The spatial test needs a documented common frame with the identical snake/scramble controls. A literal comparison of the registered fields and a synthetic threshold witness verified that different pairs of winning batches for each control cannot satisfy the requirement for gains against all spatial controls in the same two batches.

The fixed candidate set, 3 development seeds, eligibility rules, permutation baseline, one-pass thresholds and maximum two promotions permit class-correlation decisions once bank identities, checkpoints and realized sample draws are fixed. Choices do not use final data. Actual pass/fail and the eligible shot setting depend on measured signals. Record the shuffle generator and realized IDs before scoring so seeds remain portable.

For PROJECTION, distinguish total shots at each method's first qualifying grid point from shots *per setting*. Equal shots per setting give 1165824 vs 161280 cold shots here, sufficient to distinguish the two interpretations. Before EXT-002 opens the bank, designate which costs govern the twofold test (cold or ten-reuse, report both), how qualifying projection and parent batches are paired with the alignment/permutation tests, and which shot/stability records rank ties. Neither unknown acceptance nor missing device prices invalidate the registered kernel specifications. This check makes no E01–E03 learning or hardware claim.

Replay with `C:\ProgramData\Anaconda3\python.exe -B -X utf8 workstreams/reproduction/ext001_check/check.py` in a checkout with Git object `8fb105c3c2578a986c06ee40f6f318b623574879` reachable. Code commit `a6c37a1191f8d574752fc9bfdbaad97b9c91dfee`. Single CPU process, standard library, 0.784 seconds observed shell wall time. No accelerator or paid resources. [Frozen plan](PLAN.md) · [Independent executable](check.py) · [Retained measurements](observations.json)
