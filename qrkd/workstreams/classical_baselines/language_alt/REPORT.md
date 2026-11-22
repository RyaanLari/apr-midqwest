# ALT-LM-01 · Gaussian control on the native four wire angles

Across three authentic training-feature fixtures, the Gaussian and exact R1 differed by at most 0.0002245 in pair score. The maximum difference between their weighted full raw student gradients was **1.313% of the R1 gradient norm**. All three passed the prespecified descriptive closeness checks. One identical-weights checkpoint comparison also followed both relation gradients through all 30,339,456 student parameters. [Protocol](PROTOCOL.md) · [Receipt index](evidence.json)

Both methods use 32 contiguous bin means, divide by √32 at unit scale, and sum every fourth bin into a wire angle. With signed angle differences d, exact R1 computes the product of cos²(d/2), and the alternative computes exp(−Σd²/4). Each role supplies its own widths and same semantic occurrences. The teacher is detached throughout the weighted Huber loss. The original sampled edge (0,1) appears twice. The existing BASE-002 RBF instead computes distances in the full normalized 32-bin vectors and fits its bandwidth to the median positive teacher squared distance. The new four-wire Gaussian fixes its bandwidth at 1/4 without fitting it.

| Fit fixture | Max absolute angle (rad) | Max absolute score gap, student / teacher | Gaussian minus R1 Huber | Relative raw gradient difference | Raw gradient cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen common initialization 104729 | 0.3780 | 0.00003777 / 0.00020777 | −3.80e−8 | 1.313% | .999998563 |
| Saved KD step 127, seed 104729 | 0.3780 | 0.00000107 / 0.00020777 | −9.62e−8 | 0.562% | .999999798 |
| Saved KD step 127, seed 104759 | 0.3547 | 0.00013281 / 0.00022448 | −1.17e−7 | 1.029% | .999991458 |

The raw relation comparisons use the first window's selected rows, matching the native scope of the relation within B4. Both archived endpoint masks were checked over the complete first registered B4. The 104729 endpoint's full-parameter relation norms were 0.0001682711 for R1 and 0.0001673421 for Gaussian. The relative full-parameter difference was 0.555% and cosine .999999853. This composes the auxiliary term through a fixed model. No optimizer result was measured. Scoring errors, signed residuals, per-edge Huber changes, raw signed VJPs for each role, FP32/FP64 oracle checks and the exact retained feature hashes are in the raw receipts.

For |d|<π, define D(d)=−log cos²(d/2)−d²/4. Its derivative for positive d is tan(d/2)−d/2. For |d|≤ρ<π, integrating x≤tan(x)≤x sec²(ρ/2) gives d⁴/96 ≤ D(d) ≤ sec⁴(ρ/2)d⁴/96. Thus the Gaussian exceeds R1 in the principal interval, with leading gap G Σd⁴/96 near zero. The score gradient differs at cubic order. A Huber discrepancy combines teacher/student scores and their nearly cancelling residual, so its gradient error can exceed the relative kernel error.

A synthetic shift of one wire by 2π held exact R1 at 0.9587168 and moved the Gaussian from 0.9588398 to 0.00002261. Equal L2 distances of 1.25 gave equal Gaussian values of 0.6766338 while R1 was 0.6576612 versus 0.6676142 when spread over two wires. These witnesses motivate a prospectively locked out-of-domain periodicity or anisotropy control if future training angles warrant it. The fit set spans only two distinct first windows and three state/window cases. It supports local mechanistic similarity under the observed angles. Training quality and held-out equivalence remain unmeasured.

The optional comparator returns a mean Huber term for use with the existing coefficient. Bind the same native masked token rows, relative pair order and teacher identities. Application to a separate training arm requires its own matching and release. This packet changes no registered arm.

## Replay

Use source 3dbc6f7 and the assigned worktree. The project Python uses CPU2, one Torch thread, native pinned teacher and the exact fit tape. No optimizer, GPU, development or protected run occurred.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$run = 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\wikitext2-4080-four-v1-gtx1650-fallback-r1'
$ledger = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\proto001-wikitext-articles-v2'
$model = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model'
& $py -s -B -X utf8 workstreams/classical_baselines/language_alt/check.py $run $ledger $model artifacts/alt-lm-01-replay
~~~
