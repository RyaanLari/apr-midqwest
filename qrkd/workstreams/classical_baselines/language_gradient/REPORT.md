# GRAD-LM-01 · R1 gradient size in the saved WikiText-2 students

On the two saved ordinary-KD students at step 127, the weighted relation gradient was **0.00916% and 0.02168%** as large as the CE+KD gradient on each seed's first registered four-row fit batch. Its cosine with the base gradient changed sign across the two seeds. The hypothetical restored AdamW update changed by **0.00200% and 0.00447%** of the base step's L2 norm. These are local batch and checkpoint measurements. [Protocol](PROTOCOL.md) · [Machine evidence](evidence.json)

| Seed | Fit targets | Base L2 | Weighted R1 L2 | R1/base L2 | R1/base cosine | AdamW change/base step L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 104729 | 319 | 1.83692745 | 0.0001682711 | 0.00009160464 | +0.0141362 | 0.0000199990 |
| 104759 | 319 | 1.65484596 | 0.0003587774 | 0.00021680412 | −0.0248315 | 0.0000447171 |

The weighted relation uses 0.025 times mean Huber at input scale one and delta one. At the same state and batch the unweighted Huber gradient norms were 0.00673084 and 0.01435110. Pure gradient ratios rescale linearly with the coefficient. AdamW uses state-dependent moment and variance updates, so its step effect was measured at 0.025.

## Checkpoints and replay coverage

All four step-127 M1 checkpoints matched their recorded SHA-256 and final tensor hashes. Each saves 77 model entries with shared token-embedding/head storage, 76 unique trainable tensors, 30,339,456 parameters, a complete 76-tensor AdamW moment table, and GradScaler state. Every saved optimizer step counter is 127, with 127 accepted updates in its receipt. The archived AMP scale is 65,536. No serialized gradient payload appeared in the four inspected files. The two reconstructed initial students matched the initialization tensor digest independently recorded for both arms.

The CPU FP32 replay uses the frozen fit schedule and causal ownership masks, exact full-vocabulary CE and softened teacher KL, dropout zero, and the same pinned GPT-2 teacher for each comparison. The four ordered R1 pair occurrences from the first row include (0,1) twice. The base gradient is from .5 CE + .5 T²KL at T=2, normalized over all owned targets. The relation gradient is computed from the same weights and batch with fixed detached teacher targets. CE and output KD also traverse the tied vocabulary head. Its parameter is counted once. Both terms reached all 76 unique student tensors.

The terminal-model cases hold the saved post-update state fixed and evaluate either original first or last fit batch. The CPU teacher and student calculations use FP32, while historical CUDA training used FP16 autocast and gradient scaling. The replay diagnoses current gradients at those saved states. It cannot recover the historical pre-update gradients or their exact AMP rounding. The direct combined backward on the first 104729 KD anchor matched the sum of separately computed gradients within 1.50×10⁻⁷ relative L2 and 9.31×10⁻⁹ maximum absolute parameter error.

| Seed | State | Registered fit batch | Owned tokens | Weighted ratio | Cosine | Hypothetical AdamW step change/base |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 104729 | Common initialization | 1 | 319 | 2.7530e−4 | +0.01011 | — |
| 104729 | KD step 127 | 1 | 319 | 9.1605e−5 | +0.01414 | 2.000e−5 |
| 104729 | KD step 127 | 127 | 256 | 2.3100e−4 | +0.01205 | 3.424e−5 |
| 104729 | Trig R1 step 127 | 1 | 319 | 9.2523e−5 | +0.01398 | 2.026e−5 |
| 104729 | Trig R1 step 127 | 127 | 256 | 2.3438e−4 | +0.01180 | 3.458e−5 |
| 104759 | Common initialization | 1 | 319 | 2.5638e−4 | −0.00180 | — |
| 104759 | KD step 127 | 1 | 319 | 2.1680e−4 | −0.02483 | 4.472e−5 |
| 104759 | KD step 127 | 127 | 290 | 1.8868e−4 | +0.05537 | 3.488e−5 |
| 104759 | Trig R1 step 127 | 1 | 319 | 2.4545e−4 | −0.02682 | 5.102e−5 |
| 104759 | Trig R1 step 127 | 127 | 290 | 1.8785e−4 | +0.05427 | 3.461e−5 |

## Layer and optimizer diagnostics

The receipt provides both absolute norms, ratio and alignment for each block, embedding table, final layer norm and unique named parameter. The two utility anchors give the following location and direction of the effect.

| Layer | 104729 ratio | 104729 cosine | 104759 ratio | 104759 cosine |
| --- | ---: | ---: | ---: | ---: |
| Tied token embedding and head | 1.8325e−5 | −0.00631 | 5.2258e−5 | −0.01675 |
| Position embedding | 1.1962e−4 | +0.05756 | 4.5848e−4 | −0.03958 |
| Block 0 | 1.3347e−4 | +0.05343 | 4.2230e−4 | −0.10485 |
| Block 1 | 1.7850e−4 | +0.01744 | 4.8436e−4 | −0.03125 |
| Block 2 | 1.6458e−4 | −0.01106 | 3.7417e−4 | +0.00054 |
| Block 3 | 1.3210e−4 | −0.01438 | 2.9383e−4 | +0.01516 |
| Block 4 | 9.7747e−5 | −0.00012 | 2.1919e−4 | +0.00959 |
| Block 5 | 7.2405e−5 | +0.01752 | 1.6639e−4 | −0.00349 |
| Final layer norm | 1.2792e−5 | +0.02951 | 2.9992e−5 | −0.08892 |

For the two anchors, the base had 344,448 exact-zero coordinates each. The weighted relation had 19,616,263 and 19,612,130 exact zeros. No nonzero coordinate in either anchor term was subnormal. The smallest nonzero weighted magnitudes were 2.17×10⁻¹⁹ and 2.71×10⁻²⁰. A separate CPU pass reproduced both full norms and zero counts.

The virtual 128th step applies CPU FP32 AdamW to clones with the original learning rate, weight decay, epsilon, first and second moments, and step counter. It computes base and combined displacements from identical saved weights and moments using unscaled gradients. A separate FP64 moment formula gives relative displacement changes of 1.78×10⁻⁵ and 4.29×10⁻⁵. The base/combined FP32 displacement cosines were 0.999999999800 and 0.999999999000. Exactly 80.79% and 74.86% of parameter deltas were identical between the two FP32 alternatives, including all final layer norm coordinates in both anchors. Raw receipts preserve signed sparse coordinate probes with saved parameter and moments, pre-rounding and realized steps, exact zero counts and full tensor aggregates. No update was applied to a saved model or used for a score.

## Reproduce and verify

The main replay ran through commit 93e94a0 on one Torch thread with one inter-op thread and logical CPU 2. It completed all ten cases in 180.79 seconds of program wall time. The precision pass at b4fb70f used the same CPU. All data windows came from the fit ledger. No validation or held-out prediction was evaluated. The first inventory attempt used Python equality for differing JSON container types in the same architecture record. Comparing the canonical JSON serialization fixed the assertion and verified all four identities.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$run = 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\wikitext2-4080-four-v1-gtx1650-fallback-r1'
$ledger = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\proto001-wikitext-articles-v2'
$model = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model'
$checks = 'workstreams/classical_baselines/language_gradient'
& $py -s -B -X utf8 "$checks/inventory.py" $run artifacts/grad-lm-01-replay-inventory/inventory.json
& $py -s -B -X utf8 "$checks/replay.py" $run $ledger $model artifacts/grad-lm-01-replay
& $py -s -B -X utf8 "$checks/precision_audit.py" $run $ledger $model artifacts/grad-lm-01-replay-precision/precision.json
& $py -s -B -X utf8 "$checks/verify_evidence.py" artifacts/grad-lm-01-replay artifacts/grad-lm-01-replay-inventory/inventory.json artifacts/grad-lm-01-replay-precision/precision.json artifacts/grad-lm-01-replay-evidence.json
~~~
