# R2 · Classical tractability of the written QRKD circuits

Recorded 2026-11-22 in America/Chicago. B01–B05 have scoped supported answers at canonical checkpoint `a07239f9ee92c9548299d60b307f7283cfbd0efd`. The written one-block full-state kernel has a closed-form product. The stated two-block pattern can be computed by a small parity transfer, and its exact matrix product state (MPS) has a bounded bond dimension. The benchmark ranks three tested classical implementations under one CPU workload. These results concern computation and feature geometry. Student learning and physical-device benefit require their own evidence. [B04 review](../../workstreams/reviewer/reviews/B04_B1.json) · [Previous B03 evidence](../updates/U0009_scoped_model_and_mps_answers.md)

## B01 and B02 · What the encoding preserves

ArXiv v1 Eq. 15 and Fig. 3 specify a local Ry block with interleaved features followed by an ascending open CNOT staircase. The indexed OpenReview revision specifies two repetitions for full-state fidelity and one for projection. The campaign explicitly inherits the v1 chronology for the indexed revision. Its exact PDF bytes and the authors’ executed gate order remain unresolved. The first-wire Hilbert–Schmidt product, the trace of the product of two reduced density matrices, is the documented representative projection. [Versioned source map](../../research/specifications/source_audit/SRC-001-S1.md)

Within a local block, rotations about the same axis add. One sum per wire, modulo `2π`, therefore suffices for the written density-state kernels. For `d` raw features on `n` wires, any change in the `d−n` dimensional subspace that preserves those sums is invisible. The same common final unitary cancels in the global state overlap, yielding the one-block product of squared cosines of half the wire-angle differences. With two blocks the interior CNOT staircase survives. For the same two-wire example, the one-block kernel is **1/2**, the two-block kernel is **1/4**, and deleting its interior CNOT gives **0**. A suffix that factors across the first-wire cut preserves the representative projection. A CNOT crossing the cut can change it. [Derivations and numerical witness](../updates/U0004_written_fidelity.md) · [Independent review](../../workstreams/reviewer/reviews/TN-001_T1.json)

## B03 · The exact open-chain representation

From a product state, one controlled-NOT crosses each physical cut per repetition. Its two product-operator terms can at most double the number of terms across that cut. The exact bond at cut `k` after `r` staircases is bounded by **2^min(r,k,n−k)**. Thus the whole two-block state has bond at most four, and the branches used for its shortened full overlap have bond at most two. Each repetition count is fixed in these statements. The exact MPS uses shape-only identities at the boundaries and retains all state information, without selecting a numerical rank. Independent basis amplitudes, site tangents, projected values, and a separate parity recurrence verified the result. The latter covered **96 fixtures and 240 comparisons** up to 128 wires. [Proof](../../workstreams/tensor_networks/tn002/proof.md) · [MPS implementation review](../../workstreams/reviewer/reviews/B03_M1.json) · [128-wire check](../../research/evidence/TN-003-C1.json)

For the specific two-block global overlap, the interior staircase maps bits to prefix parity. Each wire needs four possible paired bra–ket parity states. Multiply the resulting 4 × 4 transfer matrices in order and square the contracted amplitude. The implementation uses arithmetic and array sizes proportional to wire count and pair count at fixed parity dimension. The exact MPS also has bounded local dimensions at fixed repetitions. Dense statevectors store exponentially many amplitudes with width. These are algorithm properties under the registered assumptions. [Algebraic formulas and storage](../../workstreams/tensor_networks/tn004/algorithm.md)

## B04 · Matched CPU costs and crossover

The three backends received the same six-row float64 feature bank with two coordinates per wire, twelve ordered pair occurrences, and signed weights for the input derivative. Each forward built a live gradient graph. The reverse phase computed the derivative of the weighted sum of pair values with respect to every raw input. The **39 fresh Windows processes** used one logical CPU and one numerical thread. Dense admission stopped at ten wires. [Frozen cost protocol](../../research/protocols/TN-004-v1.json) · [Benchmark evidence](../../research/evidence/TN-004-B1.json)

| Observable | At 2 wires, algebraic / dense / MPS (ms) | At 64 wires, algebraic / MPS (ms) |
| --- | ---: | ---: |
| One-block fidelity | 2.893 / 2.037 / 4.481 | 1.033 / 70.481 |
| Two-block fidelity | 3.405 / 1.663 / 5.965 | 5.274 / 116.560 |
| First-wire product | 1.655 / 1.527 / 2.978 | 1.037 / 43.937 |

The table uses warm **combined forward and reverse** time, aggregated as the median of five three-call block medians. Dense had the lowest combined median at two wires for all three observables. Algebraic evaluation led at **6, 10, 24, and 64 wires**. The preregistered 10% rule gives three practical ties between dense and algebraic: projection at 2 and 6 wires, and two-block fidelity at 10. At 64 wires the MPS-to-algebraic time ratios were **68.25**, **22.10**, and **42.38** in table order. [All combined and per-phase timings](../../workstreams/tensor_networks/tn004/timing_memory.csv) · [Full ranking table](../../workstreams/tensor_networks/tn004/winners.csv)

![TN-004 warm forward and reverse time in milliseconds, and process peak working-set increment in MiB, by qubit width](../../workstreams/tensor_networks/tn004/width_curves.png)

The figure shows forward and reverse medians separately, with within-cell interquartile bands, and the observed process working-set increment. Each cell had one fresh process and 15 warm calls. The bands describe within-cell variation. The peak increments were **48.94–57.29 MiB** and include interpreter and allocator effects. During the run the selected CPU was **60.0–99.2%** utilized. Across cells, late-to-early calibration ratios ranged from **0.632 to 8.04**. Cold combined times ranged from **1.746 to 11.873 s**, with one observation per cell that included first use of reverse mode and excluded process startup and imports. These observations leave clean-host crossover and precise cold rankings open. [Full measurements and host-load record](../../workstreams/tensor_networks/reports/TN-004_B1.md)

The independent accuracy check measured **8.89 × 10⁻¹⁶** maximum value error and **2.57 × 10⁻¹⁶** maximum error over 675 input-derivative components. High-precision checks also retained a two-block cancellation case in which an approximately `3.75 × 10⁻³³` reference value had a much larger relative error despite tiny absolute error. The frozen tolerance switches to absolute error below its near-zero floor. [Independent measurements](../../workstreams/reviewer/checks/tn004_results.json) · [Cancellation stress data](../../workstreams/tensor_networks/tn004/summary.json)

## B05 · Geometry and learning

Equal complete pairwise similarities fix the sampled kernel-feature geometry up to an isometry of its span. The teacher and student can still have different coordinates and predictions. In the exact three-sample witness, each corresponding teacher–student fidelity is zero while both within-model fidelity matrices agree. A shared Lipschitz readout still has positive error. This is why controlled student comparisons retain task and output supervision and test the contribution of true teacher relationships. [B05 review and exact witness](../updates/U0006_scoring_and_relations.md#what-matched-relations-can-establish)

## Evidence and regeneration

The canonical timing archive is `TN-004-B1-20261122`, executed from `7259b423bd2e1613751fa7965e1ff0fad2c0a9a0`. The supervisor elapsed time was **637.08 s**, and the measured worker sections accounted for **40.55 CPU s**. I verified all 49 retained digests, replayed the independent checker, and regenerated the summary and both timing tables from the stored cells. The embedded archived PNG has SHA-256 `f14e72526c5258da083998b74d7beb7f0871e98f286775bd0f4e0629ee5b95f3`. Its metadata identifies Matplotlib 3.10.9. A regeneration with 3.7.2 reproduced the tables and rendered the same data with different PNG pixels. [Figure-generation script](../../workstreams/tensor_networks/tn004/analyze.py) · [Retention ledger](../../research/evidence/retained/TN-004-B1-20261122.json) · [Independent task review](../../workstreams/reviewer/reviews/TN-004_B1.json)

```powershell
& '.venv/Scripts/python.exe' -s -B -X utf8 workstreams/reviewer/checks/tn004_independent.py artifacts/TN-004-B1-20261122
& 'C:\ProgramData\Anaconda3\python.exe' -B -X utf8 workstreams/tensor_networks/tn004/analyze.py artifacts/TN-004-B1-20261122 artifacts/TN-004-report-replay --plot
```

[Current approximation and training update](../updates/U0012_classical_costs_and_truncation.md) · [Generated status](../STATUS.md)
