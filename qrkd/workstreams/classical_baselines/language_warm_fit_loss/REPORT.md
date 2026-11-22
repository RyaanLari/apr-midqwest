# Warm R1’s fitting loss gap was predominantly gold-token cross-entropy

On the same 32,779 owned targets over steps 128–254, intact R1 had **+0.024421 nats per token** higher pre-update gold-token CE than ordinary KD. Its native temperature-scaled KD term was **+0.003716** higher. Under the original half-weight combination, CE contributed **86.8%** of the **+0.014068** base loss gap. The observed direction is consistent with the already known higher warm development CE. These are fitting losses from the current trajectories before each update. [Frozen scope](PROTOCOL.md) · [Results and stepwise signs](result.json)

Breaking the teacher’s auxiliary correspondence lowered mean pre-update CE by **0.005868** versus intact R1, and lowered scaled KD by **0.001070**. The broken arm still exceeded ordinary KD by **0.018553 CE** and **0.002646 scaled KD**. Its native base loss was **0.010599** higher than ordinary. The supplied teacher-swap arm leaves ordinary teacher-logit KD on the original same-row teacher. Only the detached auxiliary vector comes from the donor.

| Steps | Owned tokens | Intact − ordinary CE / KD | Broken − intact CE / KD | Broken − ordinary CE / KD |
| --- | ---: | ---: | ---: | ---: |
| 128–159 | 8,315 | +0.00702 / +0.00144 | −0.00454 / +0.00196 | +0.00247 / +0.00339 |
| 160–191 | 8,254 | +0.02806 / −0.00015 | −0.00637 / −0.00034 | +0.02169 / −0.00049 |
| 192–223 | 8,227 | +0.03389 / +0.00621 | −0.01083 / −0.00426 | +0.02306 / +0.00194 |
| 224–254 | 7,983 | +0.02903 / +0.00752 | −0.00161 / −0.00169 | +0.02742 / +0.00583 |
| **128–254** | **32,779** | **+0.02442 / +0.00372** | **−0.00587 / −0.00107** | **+0.01855 / +0.00265** |

Each entry is the sum of paired differences divided by the actual owned target count. CE is next-token cross-entropy against the gold token. The KD column uses the recorded \(T^2\,\mathrm{KL}(p_{teacher,T}\Vert p_{student,T})\) at \(T=2\), over the full vocabulary and identical owned masks. Divide it by four for the unscaled KL. Neither column includes Huber. On the whole suffix ordinary, intact and broken CE were 7.756240, 7.780661 and 7.774793. Their scaled KD means were 4.941907, 4.945623 and 4.944553.

| First arm minus second | CE higher / lower / tied | Scaled KD higher / lower / tied | Native base higher / lower / tied |
| --- | ---: | ---: | ---: |
| Intact − ordinary | 103 / 23 / 1 | 99 / 27 / 1 | 121 / 5 / 1 |
| Broken − intact | 52 / 74 / 1 | 47 / 79 / 1 | 37 / 89 / 1 |
| Broken − ordinary | 106 / 20 / 1 | 90 / 36 / 1 | 121 / 5 / 1 |

All three first forwards used the identical restored checkpoint and B4. CE and KD sums agreed bit for bit. From steps 192–254 both auxiliary arms had higher CE than ordinary on all 63 batches. The scaled KD differences changed direction in some intervals. The signs are descriptions of correlated, nonrandomized steps at one seed and cannot isolate an optimizer update, estimate population effects or establish that the fitting gap mediates the development result.

Each arm had 127 precharges, 127 applied updates, zero AMP skips or same-cursor retries, and 32,779 physical target presentations. The broken and intact arms each used 126 active first B1s with 504 ordered auxiliary occurrences and 378 distinct within-step pairs. On step 164 the first window had a singleton, zero pairs and no Huber in either arm. Both measured ordinary losses on all 256 B4 targets. Mean raw Huber across active steps was 0.023147 intact and 0.022909 broken. These quantify different target vectors under the registered mean, with effective weight 4 once per supported B4. The original native full objective reconstructed from the components within 4.02e−7 in all arms.

The sealed owner census identifies 32,976 unique prefix targets and 32,779 unique suffix targets, with zero duplicate owned offsets across them. The first resumed window still used 64 earlier context positions from the same fitting article. Overlapping contexts and potentially repeated lexical token IDs mean these are pre-update fitting measurements on new owned positions, with no independent fresh evaluation sample. The replay checked only allowed fit, tape, assignment and restore members in the two native archives. It opened no endpoint score members, models, weights, GPU or data payloads. [Source and exact archive references](replay.py)

Replay using Python 3.10+ and a fresh output file. Compact result SHA-256 is aba7e033d5b9d00fcbd6cc9baf8b331e8628a0ef5e31cdb6373a38caa09ef05c.

~~~powershell
python -s -B -X utf8 workstreams/classical_baselines/language_warm_fit_loss/replay.py --output <fresh-result.json>
~~~
