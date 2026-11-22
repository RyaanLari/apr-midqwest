# EFF-LM-01 · Exact two-block contraction on WikiText-2 fit features

The four-state transfer reproduced the two-block dense-circuit scores and the student gradient through the original 384-coordinate hidden vectors. On the **four real ordered pairs**, it took 8.35 ms for a complete two-role forward and student reverse pass in float32, compared with 14.08 ms for dense. In float64 the respective medians were 9.72 and 13.90 ms. The transfer used more saved autograd tensor storage at this four-wire size. These are timings for the relation component on one shared CPU. [Measurements and complete timings](evidence.json)

### Input, chronology and gradient

The fixture contains four student and teacher rows, raw shapes [4,384] and [4,768], extracted by the previous CPU fit-only check from W2 training article row22064, window [0,128), seed 104729. Semantic positions are 1, 42, 85 and 126. Edges (0,1), (1,2), (0,1), (2,3) preserve the original order and repeated endpoint. Each token contributes 32 contiguous bin means scaled by 1/√32, then four interleaved bin sums used as Ry angles. The tied second block reuses all four angles. The CNOT staircase runs 0→1, 1→2, 2→3 after each local Ry layer. Only the last common staircase cancels in global fidelity. Dropping the first three CNOTs changed one real student score by **0.0172947**. [Derivation](DERIVATION.md) · [Original fit fixture](../milestone1/fit_hidden.npz)

A transfer index holds two bits, one prefix XOR for each side of the overlap. Across four wires the batched implementation multiplies four 4×4 matrices in wire order and squares the resulting scalar amplitude. It performs no truncation, spectral decomposition or sampling. The independent numerical oracle assembled all elementary gates into 16×16 matrices and differentiated every appearance of each angle by the product rule. Autograd on dense, analytic transfer and exact MPS agreed with that independent oracle in all 12 preregistered depth, dtype and backend combinations. All student losses lost their derivative path when the student was deliberately detached. In the real checks the student derivative was nonzero and the Huber backward pass left the teacher detached. [Protocol](PROTOCOL.md) · [Executable oracle](measure.py)

| Two-block backend | Precision | Maximum student / teacher score error | Maximum signed raw student VJP error | Maximum .025-Huber raw student VJP error |
| --- | --- | ---: | ---: | ---: |
| Dense | float32 | 5.07×10⁻⁷ / 6.38×10⁻⁷ | 7.63×10⁻¹⁰ | 3.89×10⁻¹¹ |
| Four-state transfer | float32 | 2.37×10⁻⁷ / 1.61×10⁻⁷ | 8.87×10⁻¹⁰ | 8.47×10⁻¹² |
| Exact MPS | float32 | 3.88×10⁻⁷ / 5.59×10⁻⁷ | 8.51×10⁻¹⁰ | 3.52×10⁻¹¹ |
| Dense | float64 | 2.22×10⁻¹⁶ / 6.66×10⁻¹⁶ | 1.52×10⁻¹⁸ | 8.01×10⁻²¹ |
| Four-state transfer | float64 | 4.44×10⁻¹⁶ / 2.22×10⁻¹⁶ | 1.73×10⁻¹⁸ | 1.69×10⁻²⁰ |
| Exact MPS | float64 | 6.66×10⁻¹⁶ / 4.44×10⁻¹⁶ | 1.73×10⁻¹⁸ | 1.89×10⁻²⁰ |

The absolute limits were 3×10⁻⁶ for float32 values, 3×10⁻⁷ for float32 gradients and 10⁻¹¹ for all float64 quantities. The signed VJP uses four cotangents from −0.7 to 0.9 at equal spacing. The actual student Huber gradient has reference L2 norm 6.5861×10⁻⁵. Its relative L2 error for the transfer was 1.84×10⁻⁶ in float32 and 3.78×10⁻¹⁵ in float64. The ordered reference student scores were 0.93138845, 0.97511980, 0.93138845 and 0.98815989. Teacher scores were 0.87846585, 0.97010682, 0.87846585 and 0.97054849. The resulting weighted Huber loss was 1.8552790×10⁻⁵. [Per-method values, VJPs, cosines and thresholds](evidence.json)

### Timing and memory

All rows use the same four real pairs, both feature banks, scale one and mean Huber with λ=.025. Each method received one warm-up. The measurements contain 10 alternating-order blocks of 16 complete evaluations per method. The columns give medians over block means in milliseconds. Each total was computed before taking the median. Process memory was measured on the first call in a fresh Python process for each cell, and graph storage counts include autograd-saved views after underlying storage deduplication. Those counts exclude temporary and Python allocations.

| Depth | Dtype | Backend | Forward ms | Reverse ms | Total ms | Unique saved storage, bytes | Process high-water increase, MB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | float32 | Dense | 9.727 | 5.706 | 15.438 | 1,840 | 17.84 |
| 1 | float32 | Closed form | 7.730 | 2.168 | 10.181 | 928 | 17.38 |
| 1 | float64 | Dense | 5.220 | 2.910 | 8.093 | 3,424 | 17.23 |
| 1 | float64 | Closed form | 3.670 | 1.769 | 5.410 | 1,728 | 17.21 |
| 2 | float32 | Dense | 7.542 | 5.630 | 14.075 | 2,992 | 17.48 |
| 2 | float32 | Transfer | 5.377 | 2.676 | 8.347 | 6,128 | 17.96 |
| 2 | float64 | Dense | 7.954 | 5.987 | 13.899 | 5,728 | 16.99 |
| 2 | float64 | Transfer | 6.239 | 3.674 | 9.721 | 11,872 | 17.91 |

The two-block transfer was faster in nine of ten matched float32 blocks and all ten float64 blocks. Dense/transfer median-time ratios were 1.69 and 1.43 respectively. Observed float32 block means ranged from 10.12–29.14 ms for dense and 6.93–12.33 ms for transfer. Operating-system peak working sets across the fresh processes spanned 351.7–352.8 MB including Python and Torch. Each method has a different forward graph. The constant four-state mathematical recurrence does not imply constant-space batched Torch reverse-mode evaluation. This experiment supplies no larger-batch, end-to-end model, GPU or learning result. [Individual block means and memory records](evidence.json)

### Use and replay

The adapter preserves the public [P] ordered tensor contract. Set PYTHONPATH to the repository's src directory and execute from the repository root. CUDA capability and performance require the separate experiments-owner measurement. Do not run any model or training job to reproduce this CPU artifact. [Callable](relation.py)

```python
from workstreams.tensor_networks.language_efficiency.relation import relation

out = relation(student_raw, teacher_raw, pairs, keys=token_keys, repetitions=2)
student_scores = out.student_values
teacher_targets = out.teacher_values
relation_loss = out.weighted_huber
```

For already normalized [N,32] banks, prepared_scores(rows, pairs, repetitions=2) returns the live [P] tensor. The default transfer implementation calls qrkd.analytic.pair_values. The exact dense and MPS alternatives use the same interface. The near-term performance packet can consume the checked-in fit_hidden.npz without model weights or corpus access.

```powershell
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/tensor_networks/language_efficiency/measure.py --output artifacts/EFF-LM-01-r2-replay.json
```

Run source bb4cc35bf74b015f7832e64cf8985af847962b95; prospective protocol and adapter d7369f7. The raw record sampled Git HEAD at completion, f278719236c599c761d2419de7bfa2afb7dfa257, after the derivation-only commit. All executable bytes were identical at both commits. Measured CPU time summed over the parent and eight children was 60.44 seconds. The parent recorded 211.36 seconds elapsed after imports on the shared host. Original archive SHA-256 is 508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7. Evidence SHA-256 is 2498c43d7875de3b028ec92bf6515a99e6569a7cd9e6cb072ef59aa73d8b748f. Independent native review is pending.
