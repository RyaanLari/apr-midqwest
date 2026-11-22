# Milestone 1 · What the classical relation retains

**The one-block global fidelity on the four real WikiText-2 fit rows equals a product of four classical trigonometric factors.** The original GTX calibration compared both native implementations. Their maximum pair-value difference was 3.33×10⁻¹⁶ and their maximum signed student-input gradient difference was 1.39×10⁻¹⁷, under the registered 10⁻¹¹ absolute tolerance. That GPU gradient was with respect to the **32 pooled and normalized inputs**. A separate CPU check below follows the derivative all the way to the original 384-coordinate student hidden vector. [Source and extraction evidence](evidence.json) · [Native backend replay](native_replay.json)

### The two milestone arms

The fixed executable is `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e`. Both desktop arms use a frozen public 124,439,808-parameter GPT-2 teacher, a six-layer 30,339,456-parameter student, temperature 2, and a 0.5 mixture of task CE and output KD. **Ordinary KD slot 3** has zero relation coefficient and computes no relation score or relation-input gradient. It still updates its student through task CE and output KD. **Native trig R1 slot 0** adds 0.025 times mean Huber discrepancy with delta 1 and feature scale 1. It evaluates the explicit product in `qrkd.baselines.kernel_values`. The laptop C01 fits labeled `dense_fidelity_r1` evaluate state vectors with `qrkd.dense.pair_values`. Those fits offer timing context only for the four requested desktop jobs. This representation packet contains zero new student fits and zero development scores.

### Circuit, coordinates and information loss

For a raw final-layer-normalized token hidden vector of width D, first take 32 consecutive bin means. Each bin contains 12 student or 24 teacher coordinates. Divide the 32 resulting means by √32 at slot 0. Wire q receives the sum of bin indices q, q+4, …, q+28. Call its scalar angle θq. The circuit starts at four zeros, applies Ry(θq) to each wire, then applies CNOTs 0→1, 1→2, 2→3. The staircase is a common unitary, so it cancels from the inner product. For tokens i and j the squared global overlap is

```text
K(i,j) = ∏q cos²((θiq − θjq)/2).
```

For a difference Δq, the derivative in its first operand is −½ sin(Δq) times the other three squared-cosine factors. Its second-operand derivative has opposite sign. Each contributing hidden coordinate receives that derivative times 1/(bin width × √32). The implementation sums the derivatives of repeated endpoints. Huber adds the detached teacher as its target and scales each pair derivative by 0.025 × clip(student score − teacher score, −1, 1)/4. [Independent calculation](check.py)

A raw vector therefore contributes four grouped means up to a common scale. Exchanging information within a bin or redistributing bin means within a wire while keeping its sum fixed leaves the relation unchanged. The linear reduction has 380 null directions in unconstrained 384-space and 764 in 768-space. The downstream scalar retains a periodic, sign-insensitive comparison of the four coordinate differences. Many different differences have the same product. The teacher and student implement their respective partitions separately. Their dimensions need not match.

### Measured values and gradients

The frozen fit row is W2 `wikitext2:train:row22064`, epoch 0, token window [0,128), with prediction-row offsets 1, 42, 85 and 126. The native pair occurrence order is (0,1), (1,2), (0,1), (2,3). Together these give the first edge twice the unweighted Huber contribution of each other edge. The signed VJP used four cotangents from −0.7 to 0.9 at equal intervals. The CPU model features were extracted at seed 104729 on that same training window. Its exact initialization tensor hash matches the original C01 receipt. CPU model inference was float32. The original CUDA hidden bytes were not retained. [Four aligned CPU student and teacher feature rows](fit_hidden.npz)

All table entries are maximum absolute errors at the registered slot-0 scale. CPU comparisons use a separate NumPy value and closed-form raw-hidden Jacobian. The GPU row compares the two native implementations to each other. CPU teacher gradients exist only in the explicit signed-kernel diagnostic. In every weighted Huber check autograd returned no teacher gradient.

| Device and implementation | Student pair value | Signed student-input VJP | Teacher pair value | Weighted Huber raw student VJP | Value / gradient tolerances |
| --- | ---: | ---: | ---: | ---: | --- |
| Original GPU, dense vs trig, fp64, normalized 32-bin input | 3.33×10⁻¹⁶ | 1.39×10⁻¹⁷ | unmeasured | unmeasured | 10⁻¹¹ / 10⁻¹¹ |
| CPU native dense, fp64, 384 raw inputs | 1.11×10⁻¹⁶ | 4.34×10⁻¹⁹ | 2.22×10⁻¹⁶ | 7.62×10⁻²¹ | 10⁻¹¹ / 10⁻¹¹ |
| CPU native trig, fp64, 384 raw inputs | 0 | 2.71×10⁻¹⁹ | 2.22×10⁻¹⁶ | 4.82×10⁻²¹ | 10⁻¹¹ / 10⁻¹¹ |
| CPU native dense, fp32, 384 raw inputs | 1.82×10⁻⁷ | 2.66×10⁻¹⁰ | 2.23×10⁻⁷ | 7.57×10⁻¹² | 3×10⁻⁶ / 3×10⁻⁷ |
| CPU native trig, fp32, 384 raw inputs | 6.03×10⁻⁸ | 1.76×10⁻¹⁰ | 1.34×10⁻⁷ | 1.78×10⁻¹² | 3×10⁻⁶ / 3×10⁻⁷ |

The ordered four CPU student scores are 0.97933906, 0.98930269, 0.97933906 and 0.99393154. The matching teacher scores are 0.96166788, 0.98448608, 0.96166788 and 0.99117725. The slot-0 weighted Huber discrepancy is 2.04789737×10⁻⁶, with a nonzero maximum absolute raw student-gradient component of 3.996×10⁻⁷. The extraction used the original student initialization throughout. The CPU supplement also validated scales 1 and 2 and Huber coefficients .025, .1 and .4 at the frozen tolerances. The milestone arm uses only scale 1 and .025. [Per-case results and exact ordered scores](evidence.json)

### Measured time

On shared CPU6, a warm four-pair fp64 student forward plus complete raw-hidden VJP took a median of **1.655 ms for native trig and 3.021 ms for native dense**. Each number is the median of 10 alternating-order block means, 32 calls per block. The same frozen hidden rows and signed cotangents were used throughout. Neither includes GPT-2 inference, output KD or an optimizer update. Combined student and teacher feature extraction took 0.453 s. The entire extraction and analytic check, including imports, source hashing and model initialization, took 24.862 s. The archived GPU calibration reports 18.450 s setup, 6.183 s active calibration and 3.189 s for its disposable update; a standalone GPU parity-call duration is unavailable. End-to-end desktop timings depend on its four actual receipts. [Timing samples](native_replay.json)

### Reproduce and verify

Use the project Torch environment, a separate checkout for replay outputs, and no physical accelerator. The first command needs the two checked-in files `fit_hidden.npz` and `evidence.json` and the Git object for the fixed runner. It writes a timing record to the replay checkout. The second command is the original source-backed CPU extraction given the released canonical sources and read-only laptop receipts. [Portable replay](frozen_replay.py) · [Frozen protocol](PROTOCOL.md)

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
& $py -s -B -X utf8 workstreams/tensor_networks/milestone1/frozen_replay.py
& $py -s -B -X utf8 workstreams/tensor_networks/milestone1/check.py C:/Users/Ryaan/Desktop/qrkd C:/Users/Ryaan/.codex/worktrees/qrkd-experiments/qrkd/artifacts/rep001-base002-v2-interleave-02 artifacts/M1-fit-only-replay
```

Source-backed execution commit db2d6dc, portable native replay commit a68f9ab. The W2 fit payload SHA-256 is 07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91. The archived GPU calibration SHA-256 is 0372a67cd3c95453589c719e04c5f79411ed4b52db79e93bf32d30121ffccbee. The frozen CPU arrays SHA-256 is 508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7. The raw signed-gradient check, archived completion metadata and individual model tensor hashes are preserved with the feature evidence. [Checks and provenance](evidence.json)
