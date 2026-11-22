# Cost of the five seed-209837 WikiText-2 endpoints

All five fits applied 127 optimizer updates to the same 32,976 owned next-token targets and evaluated one terminal checkpoint on 118,080 targets across 28 articles. **Training dose was matched. Elapsed update time differed by 1.527 s (3.54%) between the fastest and slowest runs.** The endpoint observations cannot establish a quality ranking at equal elapsed time. At the shortest observed update budget of 43.174 s, COVER had completed step 127, sparse R1 at both weights step 125, ordinary KD step 123 and MiniLM step 122. The other four checkpoints have no quality observation at those steps. This cutoff uses recorded timing only. [Machine-readable results](summary.json)

| Method | Useful update s | ms / owned target | Median update ms | Validation s | Update + validation s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse R1, λ=.025 | 43.727 | 1.326 | 335.5 | 5.761 | 49.488 | Unmeasured |
| Ordinary KD | 44.312 | 1.344 | 345.1 | 5.544 | 49.856 | Unmeasured |
| Sparse R1, λ=4 | 43.871 | 1.330 | 339.7 | 5.570 | 49.441 | Unmeasured |
| Causal MiniLM, calibrated λ=.1003715 | 44.701 | 1.356 | 340.9 | 5.626 | 50.326 | 1,025.35 / 1,130 |
| Four-window COVER R1, λ=4 | 43.174 | 1.309 | 332.7 | 5.276 | 48.449 | 1,024.44 / 1,116 |

“Useful update” sums the canonical retained scientific journal, counting each logical update once. Each of the 635 outer update timers ends after CUDA synchronization and includes the native full-model forward, backward and optimizer attempt. These are elapsed host timings, with any CPU work or waiting inside those boundaries. Ratios to ordinary KD were 0.9868, 1, 0.9901, 1.0088 and 0.9743 in table order. MiniLM and COVER each also stored 127 finer-grained synchronized complete-step intervals summing to 44.099 s and 43.104 s. The three original arms retained only the outer timer. Each evaluation sum uses 28 synchronized per-article durations from its original terminal receipt. Only the timing field was projected. Peak memory is the maximum PyTorch allocator counter across the corresponding 127 useful updates. The first three journals recorded no step-level counters. [Clock and memory definitions](replay.py) · [Source digests](sources.json)

### Actual process charge

| Invocation | Charged training attempts | Native ledger s | Supervisor s | Attribution |
| --- | ---: | ---: | ---: | --- |
| LU1, three sequential arms | 381 | 180.141 | 181.063 | Shared process |
| Original MiniLM | 46 | 28.719 | 31.343 | Failed during step 46 |
| MiniLM recovery | 96 | 63.532 | 64.391 | Sealed the single terminal fit |
| COVER | 127 | 66.203 | 67.062 | One fit |

The four supervised invocations took **343.859 s** in total. This denominator counts each invocation once. Within LU1, the attributable update and evaluation timers leave 32.278 s as a shared residual. Source loading, initialization, checkpoints, serialization, process startup/exit and other host time are present in the envelope. The ledger lacks a complete disjoint per-arm allocation of those costs. COVER's attributable update and evaluation timers leave 18.613 s of its separate process envelope. The three LU1 arms ran in the displayed order, with both MiniLM segments and COVER later. [Observer and ledger bindings](sources.json)

MiniLM consumed **95.734 supervised s**, 142 physical training attempts, 140 optimizer applications and 36,846 training target presentations. The original 45 recorded applications plus 82 new applications yield the 127 unique observations in the table. Recovery also reproduced steps 33–45 after restoring step 32 (4.708 s, 3,358 targets) and skipped one overflowed step-46 presentation (1.457 s, 256 targets). The original unsuccessful step-46 call has no separate duration. Its budget-charge-to-native-exit interval was 0.303 s, including failure handling. Measured physical attempt timers sum to 50.865 s across 141 of the 142 attempts. Following only the physical applications ancestral to the returned checkpoint gives 45.006 s, substituting the 13 replay timers for the corresponding original timings. Peak allocated memory across the 141 instrumented attempts was 1,027.23 MiB, with 1,130 MiB peak reserved. The four fitting-only gradient calibration batches took another 1.246 synchronized s. After subtracting all known physical attempt timers, calibration and evaluation, 37.997 s remains across both MiniLM processes, including setup, checkpoint restoration, validation of replay, the original failure and other overhead. [Recovery accounting](summary.json)

### Scope of the comparison

All four invocations used the same 8,188 MiB NVIDIA GeForce RTX 4070 Laptop GPU, driver 610.60, compute capability 8.9 and device fingerprint. The GPU feeder was assigned logical CPU 4. The peer records describe additional CPU assignments and preparation running concurrently. They supply neither continuous host CPU/GPU utilization nor harmonized thermals, clocks, power or per-step measurements of co-load. Methods ran in separate fixed-order windows. The 127 batch-matched timings within each trajectory are repeated measurements from that run, with one order and one seed. They cannot identify an intrinsic method-level speed difference of a few percent or a quality winner for a matched time, energy or FLOP allowance.

A separate same-device EFF benchmark measured a 2.124× isolated FP32 student-VJP speed ratio for dense versus trig R1 on four pairs. Its two complete-step dense/trig ratios were 0.9874 and 0.9340. In a separate three-round instrumented profile, the median in-step relation share was 1.311% for dense R1 and 1.192% for trig R1. Those smaller profile runs timed different scopes and do not supply missing LU1 memory counters or timing-specific quality endpoints. The fixed-token comparison remains interpretable under its original design. Establishing an equal-time quality comparison would require paired endpoints observed at a prospectively common clock and its specified treatment of recovery and validation. [Pinned benchmark and profile sources](sources.json)

Reproduce the result using Python 3.10+ and the same Git objects. The calculation runs locally without models, the GPU, datasets or evaluation.

```powershell
python -B -X utf8 workstreams/quantum_extensions/language_matched_cost/replay.py --out workstreams/quantum_extensions/language_matched_cost
```
