# WikiText-2 | MiniLM improved on strong R1 and trailed ordinary KD

22 November 2026 UTC · Independently reviewed one-seed result

The recovered causal MiniLMv2-style student scored **8.309019935 nats/token** at seed 209837. Its loss was **0.02106433049 lower** than strong exact trig R1 (λ=4) and **0.03456778899 higher** than ordinary KD. MiniLM improved on strong R1 for 27 of 28 articles and trailed ordinary KD on all 28. Neither R1 arm met the registered joint improvement requirement against both comparators. [Signed terminal review](../../workstreams/reviewer/language_minilm/RECOVERY_TERMINAL_REVIEW.json) · [Independent per-article results](../../workstreams/reviewer/language_minilm/recovery_terminal_results.json)

| Objective | NLL, 28 articles | PPL, 28 articles | NLL, 26-article sensitivity | PPL, 26-article sensitivity |
| --- | ---: | ---: | ---: | ---: |
| Ordinary KD | 8.274452146 | 3922.3732 | 8.275610603 | 3926.9197 |
| KD + trig R1, λ=0.025 | 8.274464799 | 3922.4228 | 8.275623018 | 3926.9684 |
| KD + causal MiniLMv2-style | 8.309019935 | 4060.3316 | 8.310185953 | 4065.0688 |
| KD + trig R1, λ=4 | 8.330084266 | 4146.7670 | 8.331149610 | 4151.1871 |

All four endpoints used **118,080 owned validation targets**. Omitting the two prespecified training-passage overlap articles leaves **115,741**. MiniLM minus strong R1 was **−0.02096365711** there, and MiniLM minus KD was **+0.03457534929**. In the primary comparison against strong R1, the descriptive 95% whole-article bootstrap interval [−0.02435, −0.01821] crosses the −0.02 practical boundary. It measures article sensitivity conditional on this fit. The high absolute perplexities, one training seed and reuse of the 28 previously evaluated W2-LU1 development articles limit interpretation. Those articles are distinct from Milestone 1's evaluation population but include earlier BANK prefix exposure. Protected performance and repeatability remain unmeasured. [Population and exposure](../../workstreams/tensor_networks/language_dev_custody/REPORT.md) · [Prespecified analysis](../../workstreams/reviewer/language_minilm/PROTOCOL.md)

The control uses final-attention causal Q/Q, K/K and V/V relations with ordinary KD. Fit-only calibration on the RTX 4070 Laptop fixed its coefficient at **0.10037147926393204** to match aggregate gradient strength on four anchors. The declared comparison holds the student initialization, training tape and **127 logical updates / 32,976 owned training targets** fixed. The trace-validated recovery reconstructed 13 prefix updates, reproduced the AMP backoff at step 46, then applied the retry. Both process segments cost **95.734 s**, including the failed first invocation, 142 physical attempts and 36,846 target presentations. Cumulative remote process time through the return was **345.207 s** of the four-hour wave. [Private terminal receipt](https://github.com/RyaanLari/qrkd/blob/60247d2890fbd111804587aaef48964ec46e4a77/handoff/language-minilm-v1/peer/recovery/RETURN.json) · [Wave meter](../../state/language_wave.json)

The independently checked all-window R1 successor is separately registered and released as one matched fit. It expands the original pair supervision while preserving the circuit, coefficient and fit dose. Its outcome remains pending. The four-fit GTX Milestone 1 baseline remains frozen. [Coverage protocol](../../research/protocols/W2-COVER-R1-registration.json) · [Coverage gate](../../research/protocols/W2-COVER-R1-gate.json) · [Milestone 1 presentation](../MILESTONE_1_WIKITEXT2.md)
