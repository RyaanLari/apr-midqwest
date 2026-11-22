# Slide 3 source memo · Split-angle phase reupload

**Suggested headline.** The phase reupload changed student gradients and missed the predictive ranking threshold.

**Circuit caption.** Each token’s final hidden vector supplies 32 contiguous bin means. Row-L2 normalize with ε=10⁻¹². For wire q=0…3, use a_q=Σⱼz[8j+q] and b_q=Σⱼz[8j+4+q], j=0…3. Teacher width is 768 and student width is 384. Both channel multipliers are one, so a+b recovers the original R1 angle. The gate order is Ry(a) on all four wires, then CNOT 0→1, 1→2, 2→3, then Rz(b) on all four wires. Score each pair by the squared magnitude of the full-state overlap. Removing the three CNOTs while keeping both uploads gives the matched control. The original global R1 instead encodes a+b with Ry followed by a common CNOT staircase.

**Ranking caption.** For each of six known WikiText-2 fitting windows, rank six unique pairs of four predictors by teacher 1−K and compare them to the teacher’s full-vocabulary next-token Jensen–Shannon divergences at temperature 2. The statistic is within-window Spearman ρ with midranks, averaged equally across six windows. This is an input-feature diagnostic, with zero new training and no held-out score.

| Fitting B4 ID | Split Ry–CNOT–Rz | Original R1 | Same split Ry–Rz, no CNOT |
| --- | ---: | ---: | ---: |
| 10 | 0.885714 | 0.771429 | 0.885714 |
| 34 | 0.828571 | 0.714286 | 0.828571 |
| 52 | 0.771429 | 0.828571 | 0.771429 |
| 73 | 0.085714 | 0.142857 | 0.085714 |
| 94 | 0.600000 | 0.714286 | 0.600000 |
| 115 | 0.771429 | 0.828571 | 0.771429 |
| **Mean** | **0.657143** | **0.666667** | **0.657143** |

**Score and gradient caption.** Removing the CNOTs changed all 36 teacher pair fidelities and all 36 student pair fidelities by more than 10⁻¹⁰. The maximum absolute changes were 0.029623 and 0.020005. Teacher rankings agreed with the no-CNOT control in every window. Comparing candidate against original R1, median 1−cosine between gradients of the .025-weighted Huber loss with respect to the four raw 384-coordinate student rows was **0.592562**. Training-graph occurrences were 01,12,01,23, retaining the duplicated edge.

**Decision caption.** Candidate minus original mean ρ was **−0.009524** against a required **+0.05**. The candidate won **2 of 6** windows against a required **4 of 6** and equaled the no-CNOT mean. The gradient-change threshold was **0.10**. The candidate therefore did not advance. Exact two-parity contraction costs O(n) per pair after encoding. This experiment measured sensitivities of fidelity scores and input gradients on the six fitting windows.

Sources are the prospective producer registration `811be4686029e92d73c7f35a03219836782f9b91:workstreams/classical_baselines/language_noncommuting_reupload/PROTOCOL.md`, immutable native-design calculation `2980e6720342d14eeb9123b2f71860614ec7596c:workstreams/classical_baselines/language_noncommuting_reupload/measurement/result.json` (SHA-256 `fc3c826ab5f90300fce6c44ce41fc4fbec7e5e5fbdd680464b5a7b45526855a5`) and independent contraction, gradient and six-window reconstruction `205085135d1b0ccb83663250d5ad6600bcad2009:workstreams/quantum_extensions/language_noncommuting_reupload_review/field.json`. The archived predictive reference is `7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4`.
