# W2-LU1 prospective decision rule

Independent reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0`. Registered before new student scores. The first tranche proposes **one fresh paired seed, 209837**, with a frozen ordinary-KD comparator (slot 3, temperature 2, β = 0.5) and one candidate adding exact trig R1, scale 1, Huber δ = 1. A single pair provides a seed-specific exploratory observation.

## Population and recipe lock

Use the same 256 released W2 fit groups and the same predeclared native student initialization, frozen teacher and optimizer/scheduler within the seed pair. For the new development corpus, use all 28 eligible whole-article groups in the published 60-article W2 development split outside M1's 32 capped development groups. Validate full canonical text groups, train/validation disjointness, sorted document identity and exact denominator. The coordinator authorizes the lane before model scores. Official test, protected confirmation, transfer and other held-out lanes remain sealed. W2-LU1 is a development study. Scores from M1's other 32 groups do not enter it.

Before launching either fit, bind one candidate recipe, one pair of seeds/initial weights, its actual training tape and target-key digest, the fixed terminal logical update and the exact number of owned tokens. The design alternatives discussed before lock are (a) the 127-update dose with a single independently chosen larger relation coefficient or (b) 254 updates with λ = 0.025. Choice may use the separate **fit-only parameter-gradient diagnostic**. Once selected, do not evaluate other coefficients/doses or add seed pairs to this result. Record the chosen λ, all applied vs attempted updates and the exact realized owned tokens. The two arms must use identical windows, labels, masking, order and target counts. Preserve any failure, restore and skipped-update history. An unequal terminal dose cannot support the matched primary comparison.

## Endpoint and interpretation

For each seed and document $d$, retain $n_d$, candidate total NLL $L_{c,d}$ and ordinary KD total NLL $L_{k,d}$ from identical absolute next-token positions. Check identity, denominator, independent article segmentation and token ownership before calculation. The primary seed effect is

$$
\Delta_s=\frac{\sum_d (L_{c,d}-L_{k,d})}{\sum_d n_d}
$$

in nats/token. A negative value favors the candidate. Compute each arm's PPL by exponentiating its own mean NLL; the within-seed PPL ratio is $\exp(\Delta_s)$. Publish the unrounded difference and the per-seed effect even if the result is close to zero.

The practical resolution is **0.02 nats/token**. Label $\Delta_s < -0.02$ an observed material candidate benefit at this seed and dose, $\Delta_s > +0.02$ an observed material harm, and absolute difference at or within 0.02 as inside the practical band on this measurement. Preserve exact boundary equality using the existing P1-A1 convention (within 16 binary64 ULPs at the scale of the arm means, round to the boundary). Being inside the band is a descriptive observation. A single seed supplies no between-seed variance estimate and cannot establish formal equivalence, generalization over initializations, or a population-level gain.

Publish each article's $\Delta_{s,d}=(L_{c,d}-L_{k,d})/n_d$, its denominator and signed contribution to the primary result. As sensitivity, report the median article delta, improved/worsened/tied article counts and the full range of leave-one-whole-article-out, token-weighted contrasts. If reporting a 95% descriptive interval conditional on these weights and this seed, draw the 28 article IDs with replacement 10,000 times using NumPy PCG64 seed 219837 and recompute the pooled ratio each time; publish the percentile endpoints. Whole articles are the resampling units. Repeated tokens/windows and articles are not extra training seeds. Always report the prescribed candidate including negative, null or heterogeneous outcomes. Any later independent seed comparison requires its own prospective registration and budget allocation; it cannot alter this tranche.
