# Independent review of native R1 geometric retention

I reproduced the raw squared-distance decomposition and pair ranks at tensor source cd65a8142044b34c9e5f7306b55d773ee4da0140. The fit-only native wire filter retained **0.9666%** of total student pair energy and **0.4849%** of teacher pair energy. These are ratios of summed squared distances within each role. No model forward or student quality measurement was needed. [Independent evidence](geometry_review.json)

I built two rectangular operators independently and used their right singular vectors to measure raw-space projections. The 32-bin map has rank 32. The native four-wire map has rank four with all four singular values √(8/d). The wire subspace is nested in the bin subspace, giving an exact orthogonal decomposition of raw separation. The wire nullities are 380 and 764. In the zero-channel-mean subspace, the wire projector has rank three because the native range contains the constant vector.

For an isotropic unit direction u with E[uuᵀ]=I/d, E[||Pu||²]=tr(P)/d=4/d, or 1.0417% at d=384 and 0.5208% at d=768. Restricting isotropy to the centered directions yields 3/(d−1). These are direction-space expectations, without assumptions about the observed GPT-2 data distribution. The pooled empirical ratio weights individual directions by their raw squared magnitudes.

| Native pair statistic | Student | Teacher |
| --- | ---: | ---: |
| Raw squared separation lost within bins | 92.4379% | 95.7715% |
| Additional raw separation lost when bins are combined | 6.5955% | 3.7436% |
| Separation kept in four wire directions | 0.9666% | 0.4849% |
| R1 gate distance relative to its local quadratic angle distance | 98.1990% | 81.6751% |
| Four-wire energy share from the constant raw direction | 1.96e−12% | 40.6766% |

All 12 retained arrays and their 48 row hashes matched the enrollment and source registry. I checked 240 panel/pair/normalization cases, counting overlaps between panels explicitly. Numerical differences for retained fractions stayed below 3×10⁻¹⁷ and maximum fidelity difference was 4.45×10⁻¹⁶. Native [01,12,01,23] gives 24 occurrences and 18 distinct edges over six windows. Each role has six double ties from the repeated 01, with 26/4 student and 27/3 teacher concordant/discordant comparisons. In the separate 36-edge all-six panel, the student count is 51/39 and teacher 74/16, without ties. Neither dependent edges nor shared document windows are independent training trials.

A small projected Euclidean distance share does not identify discarded predictive information. The gate-distance ratio has an angle-space denominator and cannot be pooled with raw-space retention. These results support the narrow mechanism that binning and aggregation discard most raw squared separation on these enrolled fit windows. They supply no quality, feature-utility or acceleration outcome.

~~~powershell
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/classical_baselines/language_geometry_review/verify_geometry.py artifacts/native-r1-geometry-review.json
~~~
