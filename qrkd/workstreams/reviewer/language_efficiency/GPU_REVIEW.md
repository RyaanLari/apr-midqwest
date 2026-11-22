# Independent RTX 4070 Laptop benchmark review

The exact alternatives ran faster in the isolated student-feature kernel. **That gain did not consistently carry through a full optimizer step.** Trig R1 took longer than dense R1 in both timed steps. The two-block transfer was faster than dense R2 in one repeat and slower in the other. Each method used the same native initialization, four WikiText-2 windows and 319 owned targets. Each timed step included the teacher/student forward, full-vocabulary losses, student backward pass and AdamW/scaler update. [Full independent review](GPU_REVIEW.json) · [Timing observations](gpu_report.json)

| Full step | Wall time, two repeats (ms) | Owned targets/s, both repeats pooled |
| --- | ---: | ---: |
| Ordinary KD | 445.929, 448.465 | 713.33 |
| Dense R1 | 451.803, 444.441 | 711.86 |
| Trig R1 | 457.556, 475.841 | 683.52 |
| Dense R2 | 483.827, 475.414 | 665.11 |
| Exact transfer R2 | 466.295, 485.063 | 670.62 |

The read-only reviewer reconstructed the five warmups and ten measured steps. All 15 updates applied. The largest discrepancy between a logged objective and its reconstruction from CE, KD and relation terms was 1.78×10⁻⁷. Each dense/candidate comparison had zero reported difference in the scalar objective and in the signed weight update for the entire final MLP output projection. Other parameter tensors were outside that step witness. Across the two raw-feature panels, FP32 signed VJPs disagreed by at most 1.87×10⁻⁹, FP64 by 2.61×10⁻¹⁸. The separate independent CPU oracle verified the published raw taps. [Scientific receipt](gpu_receipts.json) · [CPU cross-check](CPU_REVIEW.md)

| Isolated FP32 signed student VJP | Dense / candidate median time (ms) | Paired wall speed ratio, descriptive 95% interval |
| --- | ---: | ---: |
| 4 published pairs, R1 | 4.698 / 2.258 | 2.124× [1.336, 2.753] |
| 4 published pairs, R2 | 8.214 / 5.524 | 1.536× [1.393, 1.809] |
| 16 rematerialized pairs, R1 | 5.293 / 1.727 | 3.054× [2.646, 3.461] |
| 16 rematerialized pairs, R2 | 8.209 / 5.750 | 1.557× [1.305, 1.786] |

The ratios use six alternating-order blocks per matched kernel pair. Each block averages 16 calls after four warmups per implementation. CUDA event measurements closely track the synchronized wall results. The kernel timer covers a student signed VJP. Native optimization computes teacher and student scores, Huber, and gradients through the model. The experiment supplies no timer for the relation's share of the full step. The raw wall ratios for full R1 were 0.9874 and 0.9340. The corresponding full R2 ratios were 1.0376 and 0.9801.

Every reported warm complete step started from **463,152,640 B allocated**. Ordinary KD peaked at **953,073,152 B**. All four relation implementations peaked at **953,073,664 B**. Peak reserved memory was **991,952,896 B** in every case, with zero additional reservation inside the measured steps. Whole-process RSS, driver memory and standalone relation allocation use different boundaries.

The authorized single peer invocation took **41.216014 s** internally and **42.109686 s** under the process supervisor, or **0.0116971 device-hours** on that outer clock. It exited successfully within the 27-minute cooperative and 30-minute hard limits. All checks ran on fit data. The output provides benchmarking evidence without a quality endpoint.

The peer redacted machine identifiers from its published files. The reviewer bound the three exact public byte hashes to the signed return and independently reconciled them with the step events. The final event carries the original local result digest, separately recorded in the return. The scientific checks stayed fixed under this representation change. [Signed scope and hashes](GPU_REVIEW.json)
