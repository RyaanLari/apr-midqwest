# Independent review of the classical baseline references

On 2026-11-22 UTC, all six kernel implementations and four distillation loss terms agreed with independent value and derivative references on the registered CPU fixtures. The combined SGD step differed by at most 1.39×10⁻¹⁷ in feature coordinates, and all logit coordinates agreed exactly. Reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0` recommends accepting BASE-001 as a numerical reference implementation.

## Evidence and scope

Producer `01a20188-578d-7c50-9e0a-8b861cdf3f46` froze code and protocol at `0a7e8967439b50a626d58200def4c23ceb4d94d7` and submitted results at `59d91a427ba8d0cda4ab6368c098f22e339cc0bf`. The separate tensor-network fixture and reference arrays are at `640eb8b0d8de3f64acad610876d1a66ddd0bbdad`. The reviewer code was committed at `657f764e91941a9c9da7044b94693bc430cd7d29` before the run. It loads the target module and fixtures from their pinned Git objects. [Review checker](../check_baselines.py) · [Producer's protocol](../../../research/protocols/BASE-001_v1.md)

- I checked 42 ordered kernel values and 124 input partial derivatives for linear, row-normalized Gram, cosine, RBF, polynomial and grouped trigonometric relations against the independent tensor-network fixture. The largest value error was 1.11×10⁻¹⁶ and the largest VJP error was 2.22×10⁻¹⁶. The trigonometric implementation requires complete qubit groups, so I appended one zero coordinate to that fixture alone and checked its derivative using the other coordinate in the same group. The signed cotangents exercise repeats, self-pairs and a row outside every selected pair.
- For cross-entropy and temperature-squared KL, I calculated student logit derivatives from the probability distributions. The mask excludes an invalid label and extreme student/teacher logits. A separate unequal-width RKD fixture uses positive nonuniform pair weights, repeated row combinations and Huber threshold 0.1875. I evaluated the complete normalized distance and angular losses using complex-step differentiation, and checked that scaling all student coordinates gives zero directional derivative. The largest discrepancy across the four loss values was 3.33×10⁻¹⁶.
- I checked the composed objective by predicting both logit and feature updates with independent gradients and four distinct coefficients. The teacher features, teacher logits and weights accumulated no gradients. All checks passed the prespecified absolute tolerance of 2×10⁻¹³. [Full measurements](../base001_checks.json)
- I separately reran the producer's eight baseline tests on one thread. All passed and all 88 top-level numerical metric records matched the retained JSON. The producer's broader 50-test run recorded six unrelated Windows operations failures involving line endings, symlink privilege and Git environment settings. They remain visible in its raw diagnostics. [Producer evidence index](../../../research/evidence/BASE-001_B1.json)

This run used deterministic synthetic features and aligned logit rows. It accessed no holdout, models or training trajectories. C01 and C02 require downstream quality comparisons under matched selection and training conditions.

## Replay

The recorded independent calculation used CPU PyTorch 2.5.1 and NumPy 2.4.4 with one intra-op and one inter-op thread. The shell observed 04:46:19.232 through 04:46:24.104 UTC on 2026-11-22, PID 10356. The raw reviewer metrics have SHA-256 `e1b676f16e1e4edcfc00ce2f3c971c710733748a2996433935bc599d65c2e696`.

```powershell
C:/Users/Ryaan/.conda/envs/ece313/python.exe -B -X utf8 workstreams/reviewer/check_baselines.py
```
