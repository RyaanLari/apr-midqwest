# Independent review of six additional ALT-LM-01 fit batches

**The Gaussian met the joint score and gradient thresholds on two of six batches.** Its student scores and weighted student-gradient norm/direction met their cutoffs in every batch. Four batches failed on the frozen teacher’s scores. Batch 73 had the largest teacher wire separation, 1.270 radians, and the largest absolute teacher-score error, **0.024388**, over twelve times the 0.002 cutoff. This is a fit-signal measurement at one initialization. [Independent numerical replay](numeric.json)

| Zero-based batch | Max wire angle (rad) | Max student score gap | Max teacher score gap | Relative student Huber-gradient difference | Cosine | Joint pass |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 0.459 | 0.000480 | 0.000326 | 2.815% | 0.99993723 | Yes |
| 34 | 0.999 | 0.000138 | 0.011998 | 3.538% | 0.99999659 | No |
| 52 | 0.843 | 0.000148 | 0.004588 | 3.768% | 0.99996278 | No |
| 73 | 1.270 | 0.000043 | 0.024388 | 4.507% | 0.99999584 | No |
| 94 | 1.190 | 0.000148 | 0.021952 | 4.381% | 0.99999790 | No |
| 115 | 0.326 | 0.000059 | 0.000116 | 0.543% | 0.99999951 | Yes |

The score threshold was 0.002 for both roles. The weighted raw-student gradient thresholds were relative difference ≤0.05 and cosine ≥0.995. The 0.5-radian diagnostic independently identified batches 10 and 115 as in-domain. The other four teacher angle maxima remained within the principal interval |d|<π, where the per-case finite-angle certificate still applies. Their larger angles allow larger absolute errors. At batch 73 the certificate gave a teacher score upper bound of 0.050450. The certified upper bound on the absolute weighted raw-gradient difference was 1.997e−5, with measured difference 9.301e−6. The comparison uses λ=0.025. [Verified values and bounds](numeric.json) · [Derivation](../language_r1_approx_review/ASSESSMENT.md)

## Which examples were new?

The peer’s freeze at `c2edd37a160f05909b970d2bff47b2879f94a0b3` predates the recorded run and pins six planned indices and deterministic exclusions. I independently tokenized the signed WikiText-2 training payload, rebuilt both native 127-batch tapes (seeds 104729 and 104759), then reproduced the complete B4 identities, IDs/attention/target-mask hashes, role-matched four anchors and repeated edge order. The selected batches were 10, 34, 52, 73, 94 and 115. The second target advanced from 31 because 31–33 have the same row-zero article as batch 10. Each enrolled row-zero article is distinct. Neither previously measured article appears anywhere in the six four-window groups. [Selection and exclusions](numeric.json)

The earlier three cases covered two articles, one initialization and two ordinary-KD endpoints. Their largest score error was 0.00022448 and largest relative raw-gradient discrepancy was 1.313%. Here the six new articles share a teacher, seed-104729 initialization, training corpus and comparison code with the earlier work. The new examples are from that seed’s same training tape. Sample disjointness for this diagnostic does not make the corpora, models or training histories independent. Neither 2/6 nor 3/3 estimates a population success rate, and pooling the fractions would combine different state/window selection rules. [Earlier fit-only review](../language_r1_approx_review/ASSESSMENT.md)

## What was independently reproduced?

The peer return `746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d` contains six signed case receipts with four-by-four arrays of teacher and student wire differences, plus all timing observations. I verified the six case hashes, source hashes and frozen enrollment. For each role I recomputed R1 as ∏cos²(dq/2) and the Gaussian as exp(−Σdq²/4). Independent complex-step derivatives of these score functions were scattered to both endpoints, including both copies of (0,1). Coordinate i in a student hidden row receives the adjoint of wire floor(i/12) mod 4 scaled by 1/(12√32). The teacher uses bin width 24 and its targets are held constant in the Huber gradient. I checked the resulting full [4,128,384] FP64 VJPs for the loss and for the separate signed score cotangents, including signed norms/dots, directional projections and the implied 195,072 inactive coordinates per case. Signed score VJP differences were 0.320%–0.985%. Every one of the six absolute raw-gradient and per-role score/derivative bounds passed. [Verifier](audit.py)

The initial Git return lists SHA-256s for six retained full FP32 hidden/VJP archives (13,204,051 bytes combined). Those archives were on the peer host. Independent validation at this return therefore starts with the published wire differences. The full-hidden extraction, native FP32 autograd values and zero-byte checks on actual inactive coordinates are peer measurements at this stage. This distinction matters because different hidden vectors can have the same four wire sums. [Remote custody receipt and replay inputs](numeric.json)

## Timing

On the peer's single pinned Intel Core i9-13900HX CPU thread, the pooled median of 126 cached-hidden forward/backward calls per formula was **0.6813 ms for exact R1 and 0.6586 ms for Gaussian**. The latter was faster in 85 of 126 matched repetitions. The median paired exact/Gaussian ratio was 1.034, with 5th–95th sample quantiles of 0.951–1.116. All six case-median ratios favored Gaussian (1.024–1.052). The median ratios were 1.034 when exact ran first and 1.035 when Gaussian ran first. Resampling the six case medians gives a descriptive 2.5th–97.5th percentile range of 1.029–1.043 for their geometric mean. All timings share a single process, CPU and warm library state. Each covers native relation preparation, both role scores, the Huber loss and the full raw-input student backward. No optimizer steps were timed. [Timing reconstruction](numeric.json)

The earlier local component timing used different hardware, three retained four-row tensors and a shorter operator path. Its medians favored exact R1. The two laboratories’ clocks answer different operational questions. The sufficient claim from the remote timer is a small warm same-host component advantage on these six inputs. Learning quality and whole-step speed remain open.

## Replay

Run the pinned project Python from the assigned worktree. The command opens the released training file and tokenizer plus the referenced Git blobs. It loads no models.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
& $py -s -B -X utf8 workstreams/quantum_extensions/language_r1_approx_remote_review/audit.py C:/Users/Ryaan/Desktop/qrkd
```

Verifier code `6016f67fcbf406f7b585361796df5e544c0addfa`. Prior fit-only review `0785a49e18a196f0e0ed115f44e12ae8150eed48`. [Signed scope](REVIEW.json)
