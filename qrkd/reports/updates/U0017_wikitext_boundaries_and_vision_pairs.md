# WikiText article boundaries and paired vision development | 22 November 2026

## WikiText-2 boundary flaw

The existing campaign parser treats any raw row with a single equals sign at each end as an article title. In the pinned WikiText-2 training file, transport row 13,398 matches that pattern inside a sports table legend. Its preceding and following rows continue the legend, so splitting there cuts an article into fragments. An independent reporting check on the retained train and development files counted 629 and 60 candidates, and 600 and 60 after requiring a blank transport row on both sides. The coordinator's counts-only check for official test gives 62 and 60 respectively. The proposed rule's 600/60/60 article counts match the dataset paper. The previous 629/60/62 counts describe parser spans. [Existing parser](</C:/Users/Ryaan/Desktop/qrkd/workstreams/classical_baselines/language_sources/sources.py>) · [Pinned source record](</C:/Users/Ryaan/Desktop/qrkd/workstreams/classical_baselines/language_sources/README.md>) · [WikiText-2 Table 1](https://arxiv.org/pdf/1609.07843#page=5)

Document boundaries determine where causal context resets and which next-token transitions are eligible for scoring. A versioned rebuild and independent validation are pending. The 93-target GPT-2 scorer agreement remains evidence about the exact tested inputs and their scoring masks. Corpus-wide article grouping requires the separate review. The official test check was limited to counts. [Real-model scoring review](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/reports/A04_model.md>)

## First matched vision seed

Both source-reproduction R1 development pairs finished for seed 327061. The final-epoch draw digests matched within each dataset. Four retained ledgers verified all 80 files across the pairs.

| Development split | RKD | Full QRKD R1 | R1 − RKD |
| --- | ---: | ---: | ---: |
| MNIST | 4,718/5,024 | 4,735/5,024 | +17 (+0.3384 pp) |
| CIFAR-10 | 3,565/5,008 | 3,548/5,008 | −17 (−0.3395 pp) |

These opposite signs describe one matched seed per dataset. Additional seeds are needed for a trained-seed uncertainty interval. The guarded REP scorer passed preflight access checks. Protected model scoring remains separate under the signed REP-only scope. [rkd](</C:/Users/Ryaan/Desktop/qrkd/artifacts/rep-001-v1-queue/rep001-v1-mnist-rkd-327061/epochs.json>) · [qrkd_full_r1](</C:/Users/Ryaan/Desktop/qrkd/artifacts/rep-001-v1-queue/rep001-v1-mnist-qrkd_full_r1-327061/epochs.json>) · [rkd](</C:/Users/Ryaan/Desktop/qrkd/artifacts/rep-001-v1-queue/rep001-v1-cifar10-rkd-327061/epochs.json>) · [qrkd_full_r1](</C:/Users/Ryaan/Desktop/qrkd/artifacts/rep-001-v1-queue/rep001-v1-cifar10-qrkd_full_r1-327061/epochs.json>) · [Guarded scorer checks](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reproduction/reports/REP-001_scorer_check_20261122.md>)

## Cached-teacher probe accepted

EXT-005 passed independent replay since the [two-hour checkpoint](U0016_second_hour.md). The review reconstructed 1,536 cached fidelity targets and independently replayed all fifteen 64-step probes. The cached-fidelity, classical-target and permuted-fidelity arms matched in validation hit counts at each seed. Warm relation-only forward/backward medians on 32 pair occurrences were 2.726 ms for the RBF student and 13.671 ms for the dense fidelity student. The median full-loop comparison was 0.975 s versus 1.869 s over 64 updates, with the same offline teacher cache. The accepted scope covers the frozen-feature experiment and its local CPU costs. E04 remains open. [Independent replay](</C:/Users/Ryaan/Desktop/qrkd/workstreams/tensor_networks/reports/EXT-005_review_R1.md>) · [Campaign decisions](</C:/Users/Ryaan/Desktop/qrkd/state/campaign.json>)
