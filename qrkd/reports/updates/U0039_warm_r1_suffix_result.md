# WikiText-2 | Late-start R1 raised loss despite positive fit gradients

22 November 2026 UTC · Independently reviewed paired suffix

Starting from the same saved ordinary-KD student and optimizer at step 127, adding sparse exact R1 at λ=4 raised development NLL by **0.02100451839 nats/token** versus continuing ordinary KD. Both arms applied **127 additional updates** over **32,779 owned training targets** each, with identical fit tapes and zero skipped updates. [Signed terminal review](../../workstreams/reviewer/language_warm_suffix/TERMINAL_REVIEW.json) · [Independent numerical record](../../workstreams/reviewer/language_warm_suffix/terminal_result.json)

| Seed 209837, step 254 | Mean NLL (nats/token) | Perplexity | Training-step wall (s) |
| --- | ---: | ---: | ---: |
| Ordinary KD suffix | 7.4140488864 | 1659.13 | 43.647 |
| Sparse λ=4 R1 suffix | 7.4350534048 | 1694.35 | 43.936 |

All 28 public validation articles had higher loss with R1. Every leave-one-article-out difference was positive, between **+0.020557 and +0.021458**. The descriptive 95% article bootstrap interval **[+0.019400, +0.022639]** crosses the +0.02 magnitude. The fixed 26-article sensitivity gave **+0.02101141**. The same fitted seed and the previously evaluated population constrain this inference. The ordinary arm's NLL fell from 8.274452 at step 127 to 7.414049 at step 254, a descriptive **0.860403** reduction under its extra dose. The two matched suffixes isolate the observed difference from adding R1 at that later start. [Suffix registration](../../research/protocols/W2-WARM-R1-SUFFIX-registration.json) · [Development provenance](../../workstreams/tensor_networks/language_dev_custody/REPORT.md)

The four positive gradient cosines measured before fitting did not predict better downstream loss. The late-start R1 route failed its advancement rule. The contingent warm QKV fit was not triggered, and the fresh panel and fresh seed remain unscored. The exclusive RTX 4070 Laptop invocation took **130.312 s**, with no concurrent heavy CPU job recorded. Cumulative remote process time reached **639.081 of 14,400 s**. [Prior warm diagnostic](U0038_row_l2_and_warm_probe.md) · [Private terminal bundle](https://github.com/RyaanLari/qrkd/tree/ad1ea402164e3f173fa5996db9108fa203407b22/handoff/language-minilm-v1/peer/w2-warm-r1-suffix) · [Wave meter](../../state/language_wave.json)

## Fit-only evidence and next tests

- **Teacher predictive geometry.** On six checked fitting windows, mean all-edge rank correlation with the teacher's next-token Jensen–Shannon distances was 0.629 for native R1, 0.667 for row-L2 R1 and 0.629 for full hidden cosine. The two-sided paired endpoint-shuffle tail for row-L2 minus native was 0.82419. These fitting observations leave a predictive-alignment improvement unresolved. [Signed geometry review](../../workstreams/quantum_extensions/language_predictive_review/README.md)
- **Equal-dose cost.** The five previously compared objectives each processed the same 32,976 training targets in 127 useful updates. Their useful-update clocks ranged from **43.174 to 44.701 s**. Only one arm has a score at the shortest of those clocks, so the five quality endpoints support an equal-token comparison. A common-time five-arm comparison remains unavailable. [Measured cost evidence](../../research/evidence/language-wave/WIKI-FIVE-ARM-STEP-COST.json) · [Signed cost scope](../../workstreams/tensor_networks/language_matched_cost_review/signoff.json)
- **Next mechanism checks.** One test compares the correct teacher-vector alignment against all 24 endpoint assignments on fitting inputs. The other tests replacing only the duplicated (0,1) edge with one teacher-selected missing edge. Both are fitting diagnostics and have no new GPU training grant. [Live language plan](../../state/LANGUAGE_EFFICIENCY.md) · [Single-edge screen](../../research/protocols/W2-TEACHER-EDGE-screen.json)

[Earlier five-objective comparison](../WAVE_06.md) · [Frozen Milestone 1](../MILESTONE_1_WIKITEXT2.md)
