# WikiText-2 | All-window R1 recovered some loss and still trailed KD

22 November 2026 UTC · Independently reviewed one-seed comparison

Expanding exact one-block R1 at λ=4 from the first window to all four windows reduced NLL by **0.03274886862 nats/token** versus sparse λ=4. All 28 articles improved. Its NLL remained **0.02288325086 higher** than ordinary KD, with higher loss on all 28 articles. The signed result gives **8.297335397 nats/token** and **4013.1646 perplexity** for all-window R1. [Signed terminal review](../../workstreams/reviewer/language_coverage/TERMINAL_REVIEW.json) · [Independent article statistics](../../workstreams/reviewer/language_coverage/results.json)

| All-window R1 minus reference, nats/token | 28 articles, 118,080 targets | 26 articles, 115,741 targets |
| --- | ---: | ---: |
| Sparse R1, λ=4 | −0.03274887 | −0.03269182 |
| Ordinary KD | +0.02288325 | +0.02284719 |
| Sparse MiniLMv2-style | −0.01168454 | −0.01172816 |

The 26-article sensitivity removes the two prespecified training-passage overlaps. The comparison with sparse MiniLM changes both the objective and the coverage. On the primary population, every leave-one-article-out comparison against KD was adverse. Both conditions for a coverage-matched MiniLM follow-up failed, and the fresh-seed advancement criterion failed on KD. These are previously evaluated public validation articles at one training seed, with documented earlier feature-bank exposure. [Decision rule](../../research/protocols/W2-COVER-R1-registration.json) · [Population provenance](../../workstreams/tensor_networks/language_dev_custody/REPORT.md)

The RTX 4070 Laptop fit applied **127 updates** to **32,976 owned training targets**. The same within-window graph delivered **2,030 ordered pair occurrences on 508 windows**. Sparse R1 used 507 occurrences on 127 windows. On the independently replayed first batch, all-window R1 had 0.532× the sparse relation-gradient norm and cosine similarity 0.485 at the same coefficient. Coverage changed both effective strength and direction on that batch. The measured quality difference does not isolate either cause. [Fit-tape census](../../workstreams/quantum_extensions/language_pair_coverage/README.md) · [Independent strength check](../../workstreams/tensor_networks/language_coverage_review/REPORT.md)

The supervised process took **67.062 s**. The synchronized training-step clock totaled 43.104 s, and training peaked at **1,074,202,112 B allocated** and **1,170,210,816 B reserved**. No comparator was refit. The GPU was free of active training at the terminal receipt. Remote process time through COVER was **412.269 s of 14,400 s**. [Private return](https://github.com/RyaanLari/qrkd/blob/5621290eaf294dd8979b35c78acf3324fecfa80f/handoff/language-pair-coverage-v1/peer/RETURN.json) · [Wave meter](../../state/language_wave.json)

W2-GMATCH-R1 is a separately registered preparation step. It uses four fit-only anchors to choose one sparse coefficient that matches the all-window initial gradient norm in aggregate. The CPU PCA probe changes the encoder while retaining native angle scaling. Producer fit geometry improved on its held-back fit rows, with substantial phase wrapping. Its full-model gradient check is in progress. Both follow-ups await their independent scientific outcomes. [Gradient-matched sparse protocol](../../research/protocols/W2-GMATCH-R1-registration.json) · [PCA probe status](../../state/language_wave.json) · [Frozen Milestone 1](../MILESTONE_1_WIKITEXT2.md)
