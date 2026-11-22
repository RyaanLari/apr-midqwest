# Demo timing evidence

## CPU · Exact two-block global fidelity, 64 wires

| Warm wall per relation batch | Specialized exact contraction | Exact MPS |
| --- | ---: | ---: |
| Forward, live graph | 2.2443 ms | 40.7282 ms |
| Raw-input backward, signed VJP | 3.0023 ms | 73.4228 ms |
| Forward + backward, measured per call | **5.2740 ms** | **116.5602 ms** |

The combined medians give **22.1009×** for this workload. Both methods used the same six synthetic rows, shape [6,128] with two features per wire, 12 ordered pair occurrences including repetitions and a diagonal, and signed pair cotangents. Windows logical CPU 1, one Torch intra-op and inter-op thread, one BLAS thread, FP64, PyTorch 2.7.1+cu118 on CPU. Each entry is the median of five three-call warm block medians after one warmup in its own process. The forward timer includes construction of a live graph. This is a training-relevant kernel component, with no no-grad inference or full-model training measurement. Combined timings are aggregated from actual forward-plus-backward calls, so per-phase medians need not sum to the combined median. The single observed cold combined winner at this width was MPS.

Suggested plot title: **Exact two-block relation, forward + input backward**. Label the bars **Specialized contraction** and **Exact MPS**, in warm milliseconds per 12-pair relation batch. Label the common 64-wire FP64 single-thread workload. Both methods evaluate the same R2 squared overlap with the common final CNOT staircase canceled. The specialized four-state transfer retains the inner staircase, and the MPS is exact with bond dimension two at this workload. Neither method truncates or uses shots. [Producer report](../../tensor_networks/reports/TN-004_B1.md) · [Independent review](../../reviewer/reports/TN-004_B1.md)

- Execution commit `7259b423bd2e1613751fa7965e1ff0fad2c0a9a0`. The source hashes for `src/qrkd/analytic.py` and `src/qrkd/mps.py` are `51303d2a29d305b5790618dcf3b1dfc22d7c50efbfa9564bcd206b60b220258a` and `9dad743d4cd9da00d84745f8f074469c018332884d407560003bfc092eaaf728`. [Manifest and workload source pins](../../../research/evidence/TN-004-B1.json)
- The table is at `36a55f0a85380f2422b95d0c50b96febb9e135cc:workstreams/tensor_networks/tn004/timing_memory.csv`, SHA-256 `e36a19cbb790fa6d32223eade8ccb1791f0b0ebd6994a5a42b83444e5f1d503d`. [Timing table](../../tensor_networks/tn004/timing_memory.csv)
- Both retained cells were rehashed locally and their warm block medians recomputed. Under `artifacts/TN-004-B1-20261122/cells/`, `32-analytic-f2-64.json` is `1f1f8e7b4414e5e6b08bc554d51efa3d9dcf3bc967d1d1704b7ed311a1b752d7`, and `33-mps-f2-64.json` is `f4b1ffe6738cf56ce02ac2b144f55582ebfdd363aa12085dc98f16fab56b186e`.

## GPU · Four-wire one-block relation inside a profiled WikiText-2 training step

| Mode | Same-step forward fraction | Same-step student VJP fraction | Same-step total relation fraction | Relation median | Profiled whole-step median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary KD | 0% | 0% | 0% | 0 ms | 410.4249 ms |
| Dense one-block R1 | 0.696989% | 0.613657% | **1.310646%** | 5.5484 ms | 426.2391 ms |
| Exact trigonometric one-block R1 | 0.353739% | 0.838408% | **1.192147%** | 5.3420 ms | 448.0992 ms |

The NVIDIA GeForce RTX 4070 Laptop GPU profile used native FP16 mixed-precision training with FP32 student parameters, FP16 teacher parameters, TF32 disabled, and three measured matched rounds. The fixed batch used four physical B1 causal windows of length 128 and 319 owned targets. Each relational arm evaluates four ordered pair occurrences per role on its first physical row. The relation numerator is the wall sum of two disjoint synchronized intervals. It covers both-role feature preparation and relation forward, followed by a scaled student-only VJP to the final hidden tap. The whole-step boundary runs from before the first hidden forward through synchronized scaler return. Trunk backward, bridge injection and instrumentation overhead remain in the denominator. Fractions are medians of same-step fractions. The relationship share of an uninstrumented step is unavailable.

Suggested wording: **The measured relation occupied 1.31% or 1.19% of its profiled four-wire R1 training step.** The CPU chart and GPU fractions describe different circuits and boundaries. The GPU timings show no demonstrated whole-step acceleration. GPU measurements used an NVIDIA Laptop GPU as a classical device. [Returned profile acceptance](#immutable-gpu-records)

### Immutable GPU records

- `1ee1a9385fd3daf1813c3b700f453eaff6be00d9:handoff/language-efficiency-v1/profile/peer/RETURN.json`, SHA-256 `29b092bf2f2106ad1f93c1c1804d1452d61391cb308865b976050ba5099c1e93`, and the same prefix with `result.json`, SHA-256 `06231b77a2d4a43044a7685a9138ce6331a360f64f0a469e44456b40e7e7b6f8`. Recomputed per-phase fractions come directly from the nine measured raw rows.
- The launch source is `294e909b7c8c4b33296294f90d560fdc9708d196:handoff/language-efficiency-v1/profile/peer/profile_step.py`, SHA-256 `1a622cdbfa314752c416cbbeef6ca540c25f7c4885d4e1ddb38e7df398b4c97d`. The transport and arithmetic receipt is `a50fd11:handoff/language-efficiency-v1/profile/RECEIVED.json`. The independent source and interval verifier is `50e358d:workstreams/tensor_networks/language_step_profile_review/verify.py`.
