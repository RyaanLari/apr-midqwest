# Language efficiency | RTX benchmark and the next utility pilot

22 November 2026 UTC · Signed GPU benchmark, pilot preparation

The peer ran EFF-LM-01-R1 on the **RTX 4070 Laptop GPU** at host `wiki4080-peer-01`, native PID 8340. All 15 disposable optimizer updates applied, including five warmups. The supervisor charged **42.109686 s**, or **0.0116971 GPU-hours**. Independent review accepted the scoped result at `b37aacd`. [Signed review](../../workstreams/reviewer/language_efficiency/GPU_REVIEW.md) · [Measured costs](../../workstreams/reviewer/language_efficiency/gpu_report.json) · [Private return](https://github.com/RyaanLari/qrkd/blob/29976288efd759ce41a4da60123a2b53f6d04ef7/handoff/language-efficiency-v1/peer/RETURN.json)

| Complete GPT-2 student step | Two timed repeats (ms) | Pooled owned targets/s |
| --- | ---: | ---: |
| Ordinary KD | 445.929, 448.465 | 713.33 |
| Dense R1 | 451.803, 444.441 | 711.86 |
| Trig R1 | 457.556, 475.841 | 683.52 |
| Dense R2 | 483.827, 475.414 | 665.11 |
| Exact transfer R2 | 466.295, 485.063 | 670.62 |

Each step used the same 319 owned targets and included teacher and student forwards, full-vocabulary losses, backward and AdamW. Isolated FP32 signed student VJP speed ratios on 4 and 16 pairs were **2.124× and 3.054×** for R1 and **1.536× and 1.557×** for R2, across six alternating blocks per case. Complete-step trig R1 was slower in both repeats. R2 transfer was faster in one and slower in the other. Warm peak allocation was 953,073,152 B for KD and 953,073,664 B for each relation arm. Peak reserved memory was 991,952,896 B throughout. The full-step parity witness covers the scalar objective and the final MLP output projection update. The isolated timer cannot measure how much of a full step the relation occupies. A follow-up profile is assigned to measure that share. [Numerical and timing receipts](../../workstreams/reviewer/language_efficiency/gpu_receipts.json) · [Efficiency work plan](../../state/LANGUAGE_EFFICIENCY.md)

A separate accepted cache audit verified 948 distinct teacher inputs across 2,032 visits in the frozen four-fit baseline. First-use capture could avoid 1,084 teacher forwards. The actual baseline used a live teacher. Real GPU cache throughput and break-even remain unmeasured. [Independent cache audit](../../workstreams/tensor_networks/language_cache_review/REPORT.md)

The new language authority allows **four cumulative remote GPU hours**, with an **initial one-hour pilot**. Milestone 1 remains frozen. The baseline checkpoints contain no saved gradients. A fresh fit-only CPU replay on two frozen ordinary-KD anchors measured preliminary ratios of **9.16046×10⁻⁵** and **2.16804×10⁻⁴** for the weighted relation parameter gradient at λ=0.025 relative to task-plus-KD. The prespecified rule selects λ=4 for a three-arm utility pilot at seed 209837, alongside ordinary KD and the original λ=0.025. All three arms are planned for 127 updates. Evaluation uses the other 28 released WikiText-2 validation articles, separate from Milestone 1's 32. The runner is being prepared. No new quality or protected result exists. [Current authority, budget and factor rule](../../state/language_wave.json) · [Prospective decision rule](../../workstreams/reviewer/language_efficiency/W2_LU1_DECISION.md) · [Frozen baseline](../../research/evidence/milestone1/baseline-v1.json)
