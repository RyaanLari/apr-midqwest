# The teacher-selected replacement failed the predictive coverage gate

Replacing the second 01 occurrence with the unused edge having largest native teacher R1 dissimilarity gave a **0.325% median increase** in total teacher-output JS against the **10%** cutoff. Coverage increased in **3 of 6** windows against the **4 of 6** cutoff. The selected edge equaled or beat the mean eligible missing-edge JS in **4 of 6**. The three criteria were joint, so this nomination closes at the six-window exploratory screen. No warm gradient screen was requested. [Frozen rule and gate](PROTOCOL.md)

| Fitting B4 | Chosen edge | Native total JS | Selected total JS | Change | Chosen JS | Missing-edge mean JS | Native ρ | Selected ρ |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 13 | 1.35928 | 1.05237 | −22.58% | 0.10823 | 0.28114 | 1.000 | 0.800 |
| 34 | 13 | 0.90938 | 0.86546 | −4.83% | 0.20649 | 0.15868 | 0.333 | 0.800 |
| 52 | 03 | 1.27893 | 1.64135 | +28.34% | 0.61778 | 0.50784 | 0.333 | 0.800 |
| 73 | 03 | 0.92371 | 0.92012 | −0.39% | 0.22622 | 0.24680 | −0.333 | −0.200 |
| 94 | 02 | 1.25788 | 1.27788 | +1.59% | 0.45615 | 0.31055 | 0.778 | 0.800 |
| 115 | 02 | 1.37768 | 1.39198 | +1.04% | 0.51370 | 0.40161 | 0.778 | 0.800 |

The mean chosen-edge JS was 0.35476 nats versus 0.31777 for the equal-weight missing-edge control and 0.34771 for the 01 occurrence being replaced. Mean total JS moved from 1.18448 to 1.19153 nats. Uniformly weighting the three possible replacements would give a mean total of 1.15453. Each eligible edge was chosen twice. Choice entropy was log 3 and the smallest first-to-second teacher dissimilarity gap was 0.01707. No tie was resolved on the real rows. [Compact results and fixed-edge control means](result.json)

Mean teacher R1 versus predictive rank agreement increased from 0.48148 to 0.63333 on the changed layout. The unchanged all-six mean was 0.62857. The before and after rank statistics use different edge supports and the duplicate is absent in the new list. The rank change therefore describes these four-slot layouts. Despite that change, the selected edge seldom substantially improved over the displaced occurrence. This development sample cannot answer whether the edge rule changes a student gradient or improves learning.

The compact replay used the six SHA-verified records at 7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4. It reproduced native and all-six ranks, tested tie and short-graph rules on synthetic inputs, and cross-checked each observed change as chosen-edge JS minus 01 JS. It opened no weights, logits, labels or endpoints and ran zero model calls or optimizer steps. A full-window implementation would have retained four student score occurrences and scored six unique teacher edges, two more teacher evaluations than native ordered execution, with no added model forwards. No live implementation or cost benchmark was triggered by this outcome.

Replay from the worktree using python -s -B -X utf8 workstreams/classical_baselines/language_teacher_edge/screen.py --repo . --output <fresh-result.json>. Source was frozen at 36d5b4fd7f42f262911c13ce1380a9799ae5fe1b before evaluating the criteria. The retained result SHA-256 is 87cea848344c20f1128a885d93cab98977409d9a8c5492339eeb3f0984f55bb3. [Replay source](screen.py)
