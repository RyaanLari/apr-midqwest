# Wave 7 · What the WikiText-2 follow-up measured

22 November 2026 UTC

**No R1 candidate cleared the 0.02-nat learning gate against ordinary KD.** Cold row-L2 R1 had the smallest observed cold loss at seed 209837, ahead of KD by 0.00014044 nats/token. Starting from the same warmed state, intact λ=4 R1 and its teacher-permutation control both increased loss. Two distinct entangling circuits missed their prespecified fitting gates. Evidence for the exact circuit formulas, gradients and measured costs remains useful independently of the learning outcome. [Cold comparison and article plot](WAVE_06.md) · [Warm result](updates/U0039_warm_r1_suffix_result.md) · [Permutation result](updates/U0042_warm_teacher_permutation.md) · [Circuit decisions](updates/U0041_wikitext2_circuit_screen_decisions.md)

## Student learning and measured update time

All student endpoints below use **118,080 owned targets from the same 28 previously examined WikiText-2 validation articles**, and seed 209837. NLL is the summed next-token loss divided by the owned count. The 26-article sensitivity has 115,741 targets. The cold fits each applied 127 updates to 32,976 owned fitting targets from the same initial student. The warm arms each added 127 updates and 32,779 targets from a common ordinary-KD checkpoint, reaching step 254. Compare loss differences within each section. [Population custody](../workstreams/tensor_networks/language_dev_custody/REPORT.md) · [Signed observed frontier](../workstreams/experiments/language_observed_frontier_review/REPORT.md)

| Cold objective | NLL (nats/token) | Δ vs cold KD | Complete update clock (s) | Inner synchronized updates (s) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary KD | 8.274452 | — | 44.312 | — |
| Weak sparse R1 λ=0.025 | 8.274465 | +0.00001265 | 43.727 | — |
| Strong sparse R1 λ=4 | 8.330084 | +0.05563212 | 43.871 | — |
| All-window R1 λ=4 | 8.297335 | +0.02288325 | 43.174 | 43.104 |
| Causal sparse MiniLM | 8.309020 | +0.03456779 | 44.701 | 44.099 |
| Row-L2 R1 λ=0.025 | 8.274312 | −0.00014044 | — | 42.960 |

| Warm objective | NLL (nats/token) | Δ vs warm KD | Applied-update clock (s) |
| --- | ---: | ---: | ---: |
| Ordinary KD | 7.414049 | — | 43.647 |
| Intact sparse R1 λ=4 | 7.435053 | +0.02100452 | 43.936 |
| Permuted sparse R1 λ=4 | 7.439291 | +0.02524221 | 44.109 |

Read each clock column within its own boundary. Warm intact and KD used a common observer and their invocation took 130.312 s including two suffixes, restore and scoring. The permutation used its own observer and took 79.641 s including a teacher prepass and scoring. Among the five cold arms with complete clocks, the observed nondominated set was KD, weak R1 and all-window R1. In the paired warm run KD had lower loss, update time and training allocator peaks (1,024.69/1,124 MiB allocated/reserved versus 1,025.38/1,198). The row-L2 inner clock overlapped separate CPU work. Equal-clock quality, repeat timing variability and energy remain unmeasured. [Observed coordinates and clock boundaries](../workstreams/classical_baselines/language_observed_frontier/REPORT.md) · [Permutation review](../workstreams/reviewer/language_warm_permutation/TERMINAL_REVIEW.json)

## What the warm loss components say

All 126 auxiliary teacher vectors changed under permutation while their value and slot marginals and λ=4 stayed fixed. Four comparisons at the shared warm state gave permuted-to-intact auxiliary gradient norms from 0.079× to 20.46×. The actual permutation raised development NLL by 0.00423769 versus intact R1, with 20 of 28 articles worse. It missed the predicted negative direction and the −0.0100 attenuation margin. This is one assignment and one seed. [Signed correspondence control](../workstreams/reviewer/language_warm_permutation/TERMINAL_REVIEW.json)

On the 32,779 common **fitting targets before their respective updates**, intact R1 exceeded ordinary KD by 0.024421 nats/token in gold-token CE and 0.003716 in temperature-scaled teacher KL. CE accounts for 86.8% of the observed 0.014068 base-loss gap under the existing half weights. Permuting the auxiliary vector lowered these fitting components relative to intact R1 (−0.005868 CE, −0.001070 scaled KL), yet raised terminal development loss. Ordinary teacher-logit KD kept the correct target in every arm. The decomposition tracks the observed trajectories and cannot assign their development gap to a loss component. [Component arithmetic, support and replay](../workstreams/classical_baselines/language_warm_fit_loss/REPORT.md) · [Independent component review](../workstreams/reviewer/language_warm_fit_loss/REVIEW.json)

## Frozen GPT-2 teacher under the same local evaluator

| Inference-only reference | Owned tokens | Teacher NLL | Teacher perplexity | Cold KD minus teacher NLL | Warm KD minus teacher NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 28 articles | 118,080 | 3.760394 | 42.965365 | +4.514058 | +3.653655 |
| Fixed 26 articles | 115,741 | 3.752451 | 42.625412 | +4.523160 | +3.663898 |

The teacher beat both KD checkpoints on every article. An independent replay verified all 28 original scalar receipts and the causal ownership masks. For three selected targets, the onsite CPU oracle recomputed loss and log-normalizer from the exact 50,257 FP16 logits saved by those same native forwards. Both residuals were zero under the FP64 reduction. The three rows stayed on the workstation and their digests are recorded. The RTX 4070 Laptop inference invocation took **19.032 s** and performed zero updates. The metered remote wave had used **737.754 of 14,400 s** after the run, leaving **13,662.246 s** at this checkpoint. The reference uses previously evaluated development articles. Teacher pretraining exposure is unknown. [Signed teacher review](../workstreams/tensor_networks/language_teacher_ref_review/FIELD_REVIEW.json) · [Native aggregate receipt](https://github.com/RyaanLari/qrkd/blob/fcc8fc655d0d5d6f72278d11ef55b3ba245e56a2/handoff/language-minilm-v1/peer/w2-teacher-ref/device/ENDPOINT-RETURN.json) · [Independent onsite witnesses](https://github.com/RyaanLari/qrkd/blob/fcc8fc655d0d5d6f72278d11ef55b3ba245e56a2/handoff/language-minilm-v1/peer/w2-teacher-ref/audit/CPU2-WITNESSES.json)

## Circuit evidence and isolated same-circuit cost

The one-block R1 global expression exactly evaluates a product of four squared cosines after grouping 32 coordinate-bin means into four angles. A common final CNOT chain cancels. HS1 reads out one-wire states after the chain. YCZ inserts a feature-dependent Rz upload after the chain, so its global comparison can depend on the chain. On six existing fitting windows, mean teacher predictive Spearman was −0.123810 for HS1, 0.657143 for YCZ and 0.666667 for global row-L2 R1. Each required a 0.05 mean gain and four window wins. HS1 won one, and YCZ won two. Removing the YCZ chain changed all 36 pair scores per role above the registered tolerance, while preserving all six teacher pair rankings. Its median gradient 1−cosine against global R1 was 0.59256. Both candidates closed before optimizer work or new student scores. [Representation](../workstreams/tensor_networks/milestone1/REPRESENTATION.md) · [Signed HS1](../workstreams/experiments/language_local_observable_review/REPORT.md) · [Signed YCZ](../workstreams/quantum_extensions/language_noncommuting_reupload_review/REVIEW.json)

| Same circuit within row | Workload and timing boundary | Observed exact backend cost |
| --- | --- | --- |
| One-block R1 | CPU, four pairs and one VJP on fixed features | 3.021 ms dense, 1.655 ms trig |
| One-block R1 | RTX 4070 Laptop, single 319-target B4 and three measured repeats per arm | Relation forward plus hidden derivative occupied 1.311% dense and 1.192% trig of median within-step shares. Whole-step ordering changed across repeats |
| HS1 | Single CPU core, live graph and backward, 101 repeats per scope | Paired median dense/closed time ratio 1.971 on one real window and 1.925 across six |
| YCZ | Single CPU core, six windows and 24 ordered pairs per role, 61 repeats | Exact parity-transfer forward/backward medians 8.541/8.116 ms, dense 5.731/4.193 ms |

The two-state YCZ transfer is linear in the number of wires per pair after feature grouping for its fixed open ascending chain. The dense backend was faster at the measured four wires. The GPU fractions use an instrumented complete training step and do not rank complete model throughput. [M1 numerical check](MILESTONE_1_WIKITEXT2.md) · [GPU profiling](../workstreams/tensor_networks/language_step_profile_review/REPORT.md) · [HS1 timing](../workstreams/experiments/language_local_observable_review/REPORT.md) · [YCZ timing](../workstreams/classical_baselines/language_noncommuting_reupload/REPORT.md)

## Decision checkpoint

| Open question | New scoped evidence | Evidence still required |
| --- | --- | --- |
| A05 | Four-fit GTX Milestone 1 is immutable. The new teacher and student evaluations use a different cohort | Source-faithful student schedules and eligible paired confirmation on the full registered corpus |
| C01/C02 | Student results span dose-specific one-seed comparisons. The strongest favorable cold change misses 0.02 | Repeatable practical gain versus ordinary KD and a matched MiniLM or other strong classical control under the same dose and search budget |
| C03/C04 | Permutation returned a signed one-assignment result. Effective strength shifted. Edge nomination closed on six fitting windows | Strength-matched corruption and coverage controls with paired student endpoints and fresh groups |
| E01/E02 | YCZ and HS1 changed actual scores or gradients and missed their registered predictive gates | An eligible frozen circuit, measured learning and same-objective classical recovery at matched quality and cost |
| F04 | Measured same-circuit timings and signed fixed-dose frontiers | Repeat complete timing at matched quality, energy and cost-accounted alternatives |

The **0.02-nat release condition remains unchanged**. A new fit or protected evaluation needs its own frozen, eligible protocol. The next decision is whether a distinct candidate can first justify a replicated practical learning comparison on fresh permitted groups, with shared KD, MiniLM, tape and supervision. The conditional paired-seed power and cost calculation is planning evidence. Its variance assumptions need separate validation and it authorizes zero fits. Classical recovery then targets that same frozen objective at the required gradient precision, student quality and full-step cost. The campaign continues with **32 of 46 accepted parents**, 18 supported questions, 10 open, D01 inconclusive and F05 resource-blocked. [Complete 30-question matrix](updates/U0040_partial_question_synthesis.md) · [Coordinator decisions](../state/LANGUAGE_EFFICIENCY.md) · [Live metering and authority](../state/language_wave.json) · [Conditional power and cost design](https://github.com/RyaanLari/qrkd/blob/76e3505e1f4c8955df19d366632835923cdde2f3/workstreams/reviewer/language_resolution_design/design.json)

**Published scale and Milestone 1.** The paper's source audit records an approximately 124M-parameter teacher, 30M-parameter student, batch 4 and three epochs. Reported WikiText-2 Table 3 PPL changes from 2.3409 to 2.3052 for full QRKD and 1.9547 to 1.9515 for QRKD-Q between the original and the revised table. Both versions report KD PPL 1.9573. The original paper gives teacher PPL 1.5362 under an incompletely specified evaluator and checkpoint protocol. That source value cannot be identified with the local 42.965365 reference. M1 used four development fits on the GTX 1650 Max-Q, two different seeds, 129,276 owned targets per fit, and 1,366.594 measured seconds. Its signed paired NLL effects were −0.00006601 and +0.00002540. See the untouched baseline for that packet's exact evaluation and hardware. [Documentary audit](../research/specifications/source_audit/SRC-001-S1.md) · [Milestone 1 presentation](MILESTONE_1_WIKITEXT2.md) · [Frozen Milestone 1 baseline](../research/evidence/milestone1/baseline-v1.json)
