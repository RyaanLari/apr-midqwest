# Wave 8 · A paper-sized effect under a fixed WikiText-2 schedule

22 November 2026 UTC

**Eleven independent paired seeds gave +0.000152412 nats/token for normalized R1 minus ordinary KD.** The 95% paired-seed t interval **[−0.000066369, +0.000371193]** includes zero. Its lower endpoint excludes a benefit as large as the registered **0.001329244 nats/token** for this workflow. Four seed pairs favored R1 and seven favored KD. The interval allows smaller gains and harms. [Independent review](../workstreams/reviewer/language_small_effect/CONFIRMATION_REVIEW.json) · [Scope and signature](../workstreams/reviewer/language_small_effect/CONFIRMATION_SIGNATURE.json) · [Endpoint tables](../workstreams/tensor_networks/language_small_effect_outcomes_field/CONFIRMATION.md)

## How sizing and confirmation stayed independent

Ryaan asked to test a paper-sized effect as well as retain the earlier 0.02-nat utility decisions. The primary magnitude comes from the original paper's reported QRKD-Q versus KD log-perplexity ratio. The local treatment uses exact normalized one-block R1 at λ=0.025. It holds the teacher, fitting tape and 28-article development panel fixed and matches initial student weights within each pair. Each arm applies **127 updates** to **32,976 fitting targets**, then scores **118,080 owned next-token targets**. [Pre-outcome registration](../research/protocols/W2-SMALL-R1-P8-registration.json)

| Disjoint stage | Pairs | R1 minus KD on the 28 articles | Purpose |
| --- | ---: | ---: | --- |
| Blinded variance pilot | 8 | +0.000238775 nats/token after lock | Its paired SD of 0.000528007 yielded a one-sided 90% SD bound of 0.000829960. The 80% power rule required six pairs and the 80% precision-assurance rule required eleven. |
| Independent confirmation | 11 | +0.000152412 nats/token | Registered paired inference across new seeds. The pilot contributed zero pairs to this estimate. |

The first masked readback stopped at an exact comparison of two differently rounded native sums. The reviewed correction admitted immediately adjacent binary64 values for the redundant subtotal and retained the original article numerator. The receiver reread existing receipts. The pilot completed once. The count was locked before pilot direction or mean was released. [Sizing decision and lock](updates/U0044_wikitext2_small_effect_confirmation_lock.md) · [Post-lock pilot](updates/U0045_wikitext2_postlock_pilot_and_fit_signal.md)

## Sensitivity, physical cost and C01 scope

The fixed 26-article panel (115,741 owned targets per fit) gave **+0.000152239**. Leaving out any one of the 28 articles kept the mean positive, between **+0.000148928 and +0.000161175**. Those checks vary the article subset with fitted models held fixed. The registered t interval treats the paired seed differences as independent across seeds, using the fixed tape, teacher and development articles. It does not estimate variation across corpora or training schedules. [Numerical review and replay](../workstreams/reviewer/language_small_effect/CONFIRMATION_REVIEW.json)

On the RTX 4070 Laptop, the original confirmation job charged **1,623.171 s** and sealed ten pairs. The continuation charged **130.781 s**, preserved the final KD arm's original 31 applied updates byte for byte and added its remaining 96 updates and its paired R1 fit. The union has **22 unique final arms and 2,794 updates**. No completed arm ran again. The two confirmation jobs charged **1,753.952 s** once, reaching **3,430.174 of 14,400 s** of measured language-wave use at this checkpoint. [Original terminal](../research/evidence/language-wave/W2-SMALL-R1-C-original-terminal.json) · [Recovery and prefix audit](../research/evidence/language-wave/W2-SMALL-R1-C-R2-terminal.json) · [Canonical outcome](../research/evidence/language-wave/W2-SMALL-R1-C-return.json)

**C01 remains open.** This comparison narrows the plausible benefit of one fixed, short-dose relation against ordinary KD. The broader BASE-002 WikiText tuning and resource-matched confirmation remain deferred, including the comparison against the strongest eligible classical baselines on a locked panel. Neither the registered Gaussian foil nor a protected scoring lane advanced from this result. The separate P8-GRAD fitting-only replay entered physical preflight to study parameter gradients and counterfactual optimizer displacement on retained pilot checkpoints. It contributes zero student learning endpoints. [Staged BASE-002 review](../workstreams/reviewer/base002_stage/ASSESSMENT.md) · [Question matrix](updates/U0040_partial_question_synthesis.md) · [P8-GRAD registration](../research/protocols/W2-SMALL-R1-P8-GRAD-registration.json) · [Live state](../state/LANGUAGE_EFFICIENCY.md)

[Final three-slide PowerPoint](demo/QRKD_DEMO.pptx) · [Offline PDF](demo/QRKD_DEMO.pdf) · [Speaker notes](demo/SPEAKER_NOTES.md) · [Signed deck check](../workstreams/reviewer/deadline_demo/CONFIRMED_DECK.json) · [One-command offline fidelity demo](../workstreams/tensor_networks/deadline_demo/README.md)
