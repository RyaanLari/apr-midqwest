# C fitting journals show no systematic late catch-up in gold-token CE

Across all eleven confirmed pairs, the **late-minus-early change in R1 minus KD gold-token CE was +0.00001522 nats per owned fitting target**. The pointwise paired-seed 95% interval was **[−0.00020621, +0.00023664]**. Six pairs showed a lower late relative gap and five a higher one. The effect ranged from −0.00046386 to +0.00049603 across seeds (SD 0.00032960, SE 0.00009938). The middle block showed the largest mean gap. The late block returned near the early gap, with both mean gaps above zero. This fitting evidence does not motivate dispatching a second horizon study. [Frozen analysis](PROTOCOL.md)

Differences below are **row-L2 R1 minus ordinary KD**. Positive CE means worse prediction of the observed fitting tokens on the treatment path. T² KL at T=2 measures teacher-logit agreement, with the native direction teacher to student. All intervals use eleven paired seed differences, are descriptive and pointwise, and are unadjusted across columns and windows.

| Logical updates | Owned fit targets per arm and seed | Gold CE per owner, mean [95% interval] | T² teacher-logit KL per owner, mean [95% interval] |
| --- | ---: | ---: | ---: |
| 1–42 | 10,955 | +0.00018884 [+0.00010889, +0.00026879] | −0.00000358 [−0.00004384, +0.00003669] |
| 43–85 | 11,124 | +0.00043841 [+0.00023845, +0.00063837] | −0.00006459 [−0.00019561, +0.00006643] |
| 86–127 | 10,897 | +0.00020406 [−0.00003889, +0.00044701] | −0.00014108 [−0.00036624, +0.00008408] |
| All 127 | 32,976 | +0.00027806 [+0.00013319, +0.00042293] | −0.00006960 [−0.00019214, +0.00005294] |
| Late minus early | — | +0.00001522 [−0.00020621, +0.00023664] | −0.00013750 [−0.00034276, +0.00006775] |

All eleven early gold CE gaps were positive, compared with 10 of 11 in the middle and 9 of 11 late. Over the full tape, 10 of 11 had higher treatment CE. Nine late-minus-early T² KL changes favored the candidate, and the interval spans zero. The equal-applied-update mean **native total objective**, which also includes treatment Huber, shows a smaller R1-minus-KD gap late than early (change −0.00025071, pointwise 95% interval [−0.00044033, −0.00006108]). This scalar also combines two base objectives and uses a different aggregation. It does not establish improving relative prediction of gold tokens.

## Seed results

The signed compact contains original numerators, native pre-update objective, physical accounting and the corresponding unrounded metrics. The entries below are in 10⁻⁶ nats per owned fitting target.

| Confirmation seed | CE early | CE middle | CE late | CE late−early | T² KL late−early |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1398285091 | +344.47 | +567.12 | +638.00 | +293.53 | +222.58 |
| 116040613 | +264.29 | +694.18 | +760.32 | +496.03 | −414.35 |
| 1031927677 | +385.96 | +1006.79 | +79.39 | −306.58 | −378.07 |
| 905998773 | +296.61 | +380.63 | +27.19 | −269.42 | −307.51 |
| 763944450 | +90.13 | +166.06 | −163.45 | −253.58 | −330.13 |
| 938032460 | +67.04 | +532.92 | +38.93 | −28.12 | −70.39 |
| 1602427764 | +79.76 | +393.95 | +131.98 | +52.21 | −35.95 |
| 1466639517 | +148.57 | +160.86 | +547.18 | +398.61 | +484.25 |
| 336456734 | +50.89 | −51.60 | −412.97 | −463.86 | −568.35 |
| 1242294249 | +131.59 | +674.00 | +498.09 | +366.50 | −16.14 |
| 176950108 | +217.92 | +297.59 | +99.98 | −117.94 | −98.48 |

## What the traces establish

Each value comes from a fitting B4 immediately before its optimizer update on the relevant live trajectory. The original native actor first multiplied each vocabulary tile's averaged CE and T² KL by its valid target count within the physical row, then summed the tile and row contributions. The logged numerators are already target weighted. The reducer summed those numerators at their recorded numerical precision and divided by actual owners once. Individual per-token or per-microbatch loss vectors are unavailable. Every original CE/KD field was present, and reconstruction of the original logged objective was within 6.5024×10⁻⁷ across all attempts. [Decoder and exact source bindings](README.md)

All eleven paired cold initialization, restore and teacher fingerprints matched. Both stored pre-update step-1 numerators agreed bit-for-bit in every pair. All 2,794 precharges applied, 2,571 in the first Job and 223 in recovery, with zero AMP retries. Each block applied 42, 43 and 42 updates per arm and seed respectively, across 725,472 owned fitting target presentations in the cohort. The existing 31-step, 8,109-owner ordinary-KD prefix for seed 176950108 was included once, and its first 35,334 bytes of recovered fitting journal exactly matched the original. All 22 journal hashes and their exported applied numerator and attempt-audit digests reconciled to the signed cohort. [Authority](AUTHORITY.json)

Ordinary KD's absolute CE declined across windows from 9.95560 to 9.14605 to 8.44162 nats per owner. Its T² KL levels were 6.81267, 6.19328 and 5.25605. The two arms see the same B4 at each step, matching the observed target difficulty within each pair. The fixed tape changes batches across blocks, and both models change as fitting progresses. Absolute cross-window declines therefore combine tape composition and learning. The 11 already-scored seed pairs are the replication units. Row-L2 selection previously used a favorable one-seed development result on the same validation panel, documented separately. This retrospective fitting analysis supplies no new development estimate, no independent held-out confirmation and no new gate for continuation. [Study scope and earlier selection](../language_small_effect_scope/SCOPE.md)

## Reproduction and custody

The peer's stdlib extraction ran on CPU2, native PID 39760, with exit 0. Native lifetime was 0.2710 s, interpreter CPU 0.21875 s and inner reducer wall 0.1282 s, with zero overlap with the earlier GPU process. The original outer monitor flagged one ancillary Job member still active immediately after native exit. The Job handle then closed under kill-on-close and known PIDs were absent at follow-up. Exact full process-tree drain time was unavailable. The original traces remained in peer custody.

The compact fitting outputs and operational receipt are at `9147c8845cac3c78912f27d8bc8654c9f646229e:handoff/language-small-effect-v1/peer/device/fitpath/return/`. Only fit numerators, audit fields and metadata were opened for this analysis.

| Member | Raw SHA-256 |
| --- | --- |
| FITPATH.json | `5b0c779bc1aa6d39e5e4f4514b512135523a56fcd7fd4ab20b6c1ddc1e534347` |
| NUMERATORS.json.gz | `680f256f3bfba10466661cb59e6ae1be6350eef6a8fe03c8df7b3ebf707ded19` |
| PROCESS-INTEGRITY.json | `768aa3e2573411ffc1fad98944935803fea7a2628b1ef541e64579d99dfc252c` |

The extraction source was frozen at `c4ff07f7b137b22d23edf2ce601747da29e62947`. Separate independent reduction matched the full set of seed contrasts, pointwise summaries and custody checks. [Replay command and member contract](README.md)

The independent score-free verifier reproduced 99 seed contrasts and 36 interval fields to within 1.09×10⁻¹⁹ and sealed the custody and timing scope at c3c9aae0617f2c9c9670deed7849b0ca07b55c63, workstreams/reviewer/language_small_effect_fitpath/REVIEW.json (SHA-256 55a83d904cf465df94bebbd19a747c00bbe1b0a6a435b651625071d4ecf7dd4a).
