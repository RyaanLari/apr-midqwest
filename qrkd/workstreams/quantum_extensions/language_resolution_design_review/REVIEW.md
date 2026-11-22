# Independent check of the bounded paired-seed design

The design at `76e3505e1f4c8955df19d366632835923cdde2f3` passed numerical review. All 32 common integer sample sizes agree with the independently integrated t tails, beta-derived criticals and chi-square width distribution. The maximum absolute difference in the selected power and width-assurance probabilities was 1.18e−11. The three RTX cost clocks agree exactly after direct reconstruction. [Core calculations and cost assumptions](README.md)

For at least an **80% probability** that the realized two-sided 95% CI half-width is at most half the stated magnitude, the required counts are as follows. This assurance criterion is stronger than plugging the assumed SD into the future CI.

| Magnitude in nats | SD .0005 | SD .001 | SD .002 | SD .005 |
| --- | ---: | ---: | ---: | ---: |
| .001329244 | 6 | 14 | 44 | 237 |
| .002967665 | 4 | 6 | 12 | 54 |
| .020000000 | 2 | 3 | 3 | 4 |

In the producer's bounded design eight disjoint development-only seed pairs estimate the paired SD. With seven degrees of freedom, the one-sided 90% upper SD bound multiplies the sample SD by **1.5718733**. At its cap of 72 fresh confirmation pairs, the largest qualifying pilot SD is 0.001686832 for the smaller benchmark or 0.003766017 for the larger. For the smaller benchmark, hypothetical pilot SDs of .0005 and .001 require 10 and 29 fresh pairs. Hypothetical SDs of .002 and .005 would require 99 and 567 fresh pairs under the rule and exceed the cap. The design's minimum of eight fresh pairs still applies when a table cell falls below eight. Pilot outcomes do not enter the confirmation estimate. The two published magnitudes should be interpreted according to the prospectively declared primary benchmark, without selecting a favorable target after the pilot.

The full optional allocation of 8 plus 72 pairs at a proposed reserve of 150 seconds per pair models 12,000 seconds, or 3h20m. The reserve exceeds each historical clock but has no measured guarantee against startup, jitter, retries or changed hardware. Reaching either a cost or information cap before the prespecified sample size leaves the contrast unresolved. This signed check covers a conditional proposal. It supplies no additional seeds, validation outcomes or approval to train.

```powershell
C:\ProgramData\Anaconda3\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_resolution_design_review/assurance.py
```
