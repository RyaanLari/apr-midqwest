# WikiText-2 language utility wave

22 November 2026 UTC · One matched development seed

**Ordinary KD had the lowest development NLL among the five signed objectives.** Weak R1 stayed near KD. Expanding λ=4 R1 from one to four supervised windows improved it relative to sparse λ=4, while all-window R1 still trailed KD by 0.02288 nats/token. Causal MiniLMv2-style also trailed KD. These findings apply to seed 209837 and the registered 127-update dose. [Sparse comparisons](updates/U0033_wikitext_utility_and_matched_control.md) · [MiniLM comparison](updates/U0036_minilm_matched_result.md) · [All-window comparison](updates/U0037_all_window_r1_result.md)

| Objective | Development NLL (nats/token) | Perplexity | Δ NLL vs KD |
| --- | ---: | ---: | ---: |
| Ordinary KD | 8.274452146 | 3922.3732 | 0 |
| Sparse trig R1, λ=0.025 | 8.274464799 | 3922.4228 | +0.00001265 |
| Sparse trig R1, λ=4 | 8.330084266 | 4146.7670 | +0.05563212 |
| All-window trig R1, λ=4 | 8.297335397 | 4013.1646 | +0.02288325 |
| Causal MiniLMv2-style | 8.309019935 | 4060.3316 | +0.03456779 |

![Horizontal plot of WikiText-2 effects against ordinary KD with a zero line, practical band and descriptive whole-article bootstrap intervals](wiki_utility_effects.png)

Each arm scored the same **118,080 owned targets from 28 public validation articles**. The fixed 26-article sensitivity, which omitted the two articles with registered training-passage overlap, preserved the result directions. Nine original articles had prior BANK validation prefixes and seven different ones had late prefixes. The resampling bars describe variation among articles conditional on one trained seed. Seed-to-seed repeatability, practical equivalence and protected performance remain unresolved. The native coverage rule and sparse MiniLM use different pair support. Their comparison alone cannot isolate the effect of the objective. [Population provenance](../workstreams/tensor_networks/language_dev_custody/REPORT.md) · [Deterministic plot source](wiki_utility_effects.py)

## What the circuit and measurements support

The written one-block circuit reduces exactly to a product of four squared cosines of half-angle differences. Its 32 normalized bin means feed four aggregate angles. This leaves many distinct hidden vectors with the same relation value. On one instrumented RTX 4070 Laptop batch, the relation forward and student hidden-input derivative occupied a median **1.311%** of the full step for dense R1 and **1.192%** for trig R1. Whole-step timing changed sign across three repeats. [Exact formula and feature map](../workstreams/tensor_networks/milestone1/REPRESENTATION.md) · [Signed step profile](../workstreams/tensor_networks/language_step_profile_review/REPORT.md)

The matched utility phase and its two efficiency runs charged **412.269 s** of the **14,400 s** remote allowance, including the failed MiniLM segment and its successful recovery. The separately authorized GMATCH calibration added **19.922 s**, taking the observed total to **432.191 s**. The frozen four-fit GTX Milestone 1 involved different seeds, hardware and evaluation targets and remains separately reported. [Wave meter](../state/language_wave.json) · [Milestone 1 presentation](MILESTONE_1_WIKITEXT2.md)

## Next decisions

- All-window R1 changed both coverage and effective gradient strength. On the first fit batch it had 0.532× the sparse gradient norm and cosine similarity 0.485 at the same λ. The utility gate closed its coverage-matched MiniLM and fresh-seed follow-ups.
- The separate GMATCH device return reached **λ=5.26823035** on four same-article fit anchors, above its prespecified ceiling of 3.2. The earlier CPU forecast was 5.26301. The device receipt records zero fit attempts and zero scores. Independent terminal arithmetic is pending. [Gradient-match protocol](../research/protocols/W2-GMATCH-R1-registration.json) · [CPU forecast and source review](../workstreams/reviewer/language_strength_match/PRELAUNCH_REVIEW.json) · [Private device terminal](https://github.com/RyaanLari/qrkd/blob/a40d2012b9058275772f4fb4d66dfba921d568ae/handoff/language-pair-coverage-v1/peer/gmatch/latest-run-status.json)
- The separate PCA encoder retained more fit-pair energy, with teacher angle magnitudes above π in 15 of 48 checked occurrences. Its λ=4 full-model gradient ratio had median **7.99235×** on three seed-104729 batches, outside the 0.01–0.10 gate. This stopped the fixed candidate before updates or scoring. The CPU8 supervisor measured **42.234 s**. A separately registered row-L2 encoder is at the fit-only CPU stage. [Geometry review](../workstreams/classical_baselines/language_geometry_review/PCA_REVIEW.md) · [Signed gradient ruling](../workstreams/classical_baselines/language_geometry_review/PCA_GRAD_REVIEW.md) · [Row-L2 prospectus](../research/protocols/W2-L2-R1-registration.json)

The next learning claim requires a reproducible improvement against ordinary KD and matched MiniLM. Classical recovery tests can then target that exact frozen objective and compare gradient fidelity, student quality and full-step cost.
