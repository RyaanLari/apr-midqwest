# Conditional paired-seed resolution for WikiText-2

For a hypothetical fixed 127-update comparison of ordinary KD and weak R1, the smaller published effect requires **4 to 113 independent seed pairs** for 80% two-sided power over the four assumed paired SDs. A plug-in 95% interval half-width of half that effect requires **5 to 220 pairs**. The range is driven by an unmeasured between-seed variance. Every count is a total number of independent seed pairs for one contrast. The existing study supplied one seed for the particular learning observations. Neither its 28 articles nor 127 optimization steps supplies additional training-seed replicates.

The reported effect magnitudes are ln(1.9573/1.9547) and ln(1.9573/1.9515) nats per owned target, from distinct QRKD-Q source revisions. They calibrate sensitivity to a magnitude. The actual local candidate, source trainer, training dose and method labels differ. A central test at a true effect magnitude of 0.02 assesses rejection of zero. Demonstrating that a benefit exceeds 0.02 requires a null boundary of −0.02 and an alternative beyond it. At the boundary the one-sided rejection probability equals alpha.

| True improvement, nats | Assumed paired SD | n for 80% one-sided power | n for 80% two-sided power | n for 95% plug-in half-width ≤ δ/2 | Cold attributable h | Allocated cold h | Warm sensitivity h |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| .001329244 | .0005 | 3 | 4 | 5 | .14 | .17 | .18 |
| .001329244 | .0010 | 6 | 7 | 12 | .33 | .40 | .43 |
| .001329244 | .0020 | 16 | 20 | 38 | 1.05 | 1.27 | 1.38 |
| .001329244 | .0050 | 89 | 113 | 220 | 6.07 | 7.38 | 7.96 |
| .002967665 | .0005 | 2 | 3 | 3 | .08 | .10 | .11 |
| .002967665 | .0010 | 3 | 4 | 5 | .14 | .17 | .18 |
| .002967665 | .0020 | 5 | 6 | 10 | .28 | .34 | .36 |
| .002967665 | .0050 | 19 | 25 | 47 | 1.30 | 1.58 | 1.70 |
| .020000000 | .0005 | 2 | 2 | 2 | .06 | .07 | .07 |
| .020000000 | .0010 | 2 | 2 | 2 | .06 | .07 | .07 |
| .020000000 | .0020 | 2 | 3 | 3 | .08 | .10 | .11 |
| .020000000 | .0050 | 3 | 3 | 4 | .11 | .13 | .14 |

Hours are projected for the larger of the two-sided power and plug-in precision counts. For this grid the precision count always meets both design conditions. The two conditions describe power under a fixed alternative and width with the hypothesized SD plugged in. They do not guarantee any particular joint outcome.

## Tail and interval calculation

Take candidate minus control, with true mean −δ for a benefit. Assume independent normally distributed paired-seed differences with common SD σ on the named fixed article panel. For n≥2 and ν=n−1, write the alternative t statistic as (Z−δ√n/σ)/(C/√ν), with independent standard normal Z and chi variate C of ν degrees of freedom. For a positive central two-sided critical c, our code integrates Φ(δ√n/σ−cC/√ν) plus Φ(−δ√n/σ−cC/√ν) against the chi density. One-sided lower-tail power uses only the first term and the corresponding one-sided critical value. A significant result in the wrong direction would count toward two-sided rejection but would not support a directional benefit claim.

The numerical calculation inverts the incomplete beta for t criticals and directly integrates the chi density. At δ=0 it gives .025 in each tail for seven sample sizes from 2 to 250. At n=2 the .975 critical is 12.7062. The search verifies the previous integer falls below the relevant threshold whenever the selected n exceeds 2. This matters with very few seeds and unknown variance. The fixed-n interval half-width is t(.975,ν) S/√n. The table substitutes σ for the future sample SD S. That substitution does not guarantee the realized width or give its exact mean at small n. For the 220-pair scenario, the probability of attaining the target width at its planned n is 0.516 under the model. `grid.json` gives this probability for every cell. Seed heterogeneity, nonnormal differences, panel transport and selective reuse of a motivating seed would change the interpretation.

## Projected time per pair

We reconstructed the measured attributable clocks for two existing 127-step cold arms from the 254 update timers and 56 article-scoring times on the RTX 4070 Laptop. They sum to **99.3442 s per pair**. The separately timed three-arm cold invocation used 181.063 s outer wall. An even two-thirds allocation gives a modeled **120.7087 s**. That allocation assumes shared process overhead scales with arm count and is not an observed isolated two-arm wall time. A separate warm two-arm suffix invocation actually took **130.3120 s** after its shared checkpoint already existed. Its model state, regularizer coefficient and presentation count differ, and its clock excludes generating that checkpoint. Those definitions correspond to the final three columns. None supplies a verified extrapolation to the published full training regime.

The clock records, source digests, and per-pair contributions are in `cost.json`. No new training, GPU time, outcomes or scientific authorization entered this independent design review. The original study conclusions remain tied to their observed seeds and datasets.

```powershell
C:\ProgramData\Anaconda3\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_resolution_design_review/check.py
C:\ProgramData\Anaconda3\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_resolution_design_review/cost.py
```
