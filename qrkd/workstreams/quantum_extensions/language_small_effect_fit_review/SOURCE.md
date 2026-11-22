# W2-SMALL-R1-P8-FIT source and reduction review

The pilot fitting signal is a pre-update loss value. At a fixed step, the ordinary base term averages the CE and T²-scaled teacher-to-student KL numerators with weights 0.5 over the same owned predictors across four physical windows. The teacher and student head compute full-vocabulary logits under CUDA FP16 autocast. The loss promotes these logits to FP32, sums CE and KL in FP32 per microbatch, and logs detached scalars accumulated in Python. The relation uses FP32 pooled features with autocast disabled. The historical reader checks the reconstructed objective against the original 3×10⁻⁶ absolute tolerance. Tiny positive auxiliary contributions can be smaller than the precision of the combined scalar; the original raw Huber is the source for positivity.

The relation selects the first physical window only. It compares matching predictor rows of the normalized, 32-bin teacher and student features through the same four-wire product of squared cosines. With duplicate ordered edges 01,12,01,23 eligible by endpoint count, H is the mean delta-1 Huber discrepancy over occurrences. The raw scalar is multiplied once by .025 for A. A/B is computed for each applied step. The true numeric zero H=0 on nonempty input and no raw H on an empty graph both have A=0. Only the former enters the H distribution. A positive step with four edges does not prove every edge had positive loss. The log gives an aggregate H, not the individual signed residuals.

The signed native actor tracks global physical precharges and per-arm attempts, verifies the Adam step and GradScaler callback, restores CPU/CUDA RNG after verified skips and increments the logical cursor only on an applied update. Our source review reproduced the identities at native commit `31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734` for the original `handoff/language-small-effect-v1/runner/fit.py` (SHA-256 `06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f`), historical `l2-r1-pre/runner/objective.py` (`73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f`) and row-L2 wrapper (`ecd27f7401eb8a12625bdcaadd5946fdfd518bfad40167fa56cac58717ea61eb`). The native sources are pinned by `exact_route.py`. The predeclared field protocol is `43407ad0d905a6d1b2ddf94600a7ff99a88d9d71:workstreams/classical_baselines/language_small_effect_fit_signal/PROTOCOL.md`.

## Prospective count and synthetic checks

| Step scope | Steps per seed | Owned base targets | Ordered auxiliary edges | Distinct edges summed within step |
| --- | ---: | ---: | ---: | ---: |
| All | 127 | 32,976 | 507 | 380 |
| 1–42 | 42 | 10,955 | 168 | 126 |
| 43–85 | 43 | 11,124 | 172 | 129 |
| 86–127 | 42 | 10,897 | 167 | 125 |

The signed training witness has three edges at step 112 and four at all other steps. All 127 graphs are nonempty. Across eight seeds it implies 1,016 applied treatment updates, 263,808 owned training targets, 4,056 ordered edge occurrences and 3,040 distinct-within-step edge occurrences. Across-seed aggregation weights each step equally. The middle interval includes 43 steps per seed. The eight trajectories reuse the original fit tape.

`check.py` independently compares the original one-seed row-L2 fitting journal against every graph and batch in the signed tape. It computes the weighted scalars from the archived binary floats as rational numbers and records the median after reducing each step. In the older 127-update calibration journal all H values are positive and the median A/B is about 3.08×10⁻⁷. This value is historical. The protocol tests the eight actual P8 training trajectories separately.

The same reader excludes a deliberately distinguishable synthetic skipped attempt from all scientific metrics while charging its 319 tokens. It rejects inconsistent callback, Adam and RNG fields. The synthetic 8×127 fixture has pooled median H=0.125 but median of per-seed medians zero, and distinguishes empty graphs from numeric zeros. The field summaries describe fitting losses only. For example, at θ=0 the auxiliary scalar ½(1+kθ)² equals ½ for every k while its derivative is k. A loss ratio cannot identify a parameter-gradient ratio or an optimizer displacement.

```powershell
python -B -X utf8 workstreams/quantum_extensions/language_small_effect_fit_review/check.py
```
