# Independent GRAD-LM-01 review

The usual R1 coefficient of 0.025 produced a small, nonzero parameter gradient on each saved ordinary-KD student. An independent full-model backward on 319 owned fit targets per seed reproduced the weighted R1/base ratios to within 4.8 × 10⁻⁷ relative error. Both checks counted the tied embedding and output head once among 30,339,456 parameters. [Independent per-tensor results](model_anchors.json)

| Seed | Independently reproduced gradient ratio | Cosine with base gradient | Relative change to the virtual AdamW step at 0.025 |
| --- | ---: | ---: | ---: |
| 104729 | 0.0000916046 | +0.0141364 | 0.0000199990 |
| 104759 | 0.0002168042 | −0.0248313 | 0.0000447171 |

I reconstructed the 128th AdamW step from the original weights, first moments and second moments on 1,216 signed coordinate occurrences across eight checkpoint and batch combinations. Both FP32 displacements matched the archived ones at every occurrence. The largest discrepancy for the independently derived FP64 displacement was 1.36 × 10⁻²⁰. Whole-step norms come from reaggregation of the producer’s per-tensor sufficient statistics. Historical CUDA mixed-precision gradients were unavailable. [Optimizer replay](optimizer_receipts.json)

**The fit-only selector chooses λ = 4.** Its predicted median gradient ratio is 0.02467 and its maximum is 0.03469. At λ = 1 the median is 0.00617, below the 0.01 target. At λ = 16 the maximum is 0.13875, above the 0.10 ceiling. These are gradient ratios at fixed weights. The realized optimizer step and development effect at the new coefficient require measurement.

The coordinator communicated the two anchor identities and decision rule before the gradient returns. The immutable Git snapshot includes the two measured fit ratios and precedes fresh development scores. The registration fixes one new paired seed, 209837, and 127 updates for ordinary KD and R1 at each of 0.025 and 4. The primary evaluation has 28 development articles and the predeclared passage-overlap sensitivity has 26. [Review record and replay commands](GRAD_REVIEW.json)
