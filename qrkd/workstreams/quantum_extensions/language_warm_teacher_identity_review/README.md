# Warm teacher-target correspondence

At one frozen WikiText-2 student checkpoint, correct teacher correspondence ranked **fourth among all 24** ways to assign four intact teacher target vectors. Its mean signed cosine with the ordinary CE+KD gradient was **+0.02679**, compared with **+0.01717** averaged over all nine assignments that changed every target. Eight of those nine had a lower score than the true mapping. The reversed window assignment scored higher, at **+0.02866**. Every assignment had a positive mean. In these four windows, correspondence affected direction and magnitude, and positive average alignment survived complete reassignment.

| Fitting B4 (zero-based) | Correct-target signed cosine | Smallest–largest auxiliary norm under full reassignment, relative to correct target |
| ---: | ---: | ---: |
| 127 | +0.067633 | 0.152–1.903 |
| 128 | +0.003875 | 2.558–5.553 |
| 129 | +0.020634 | 0.283–0.595 |
| 130 | +0.015028 | 0.089–0.802 |

The student remained at 127 completed ordinary KD updates. Its four ordinary gradients used 256, 293, 256 and 256 owned training targets. Each auxiliary used the same four ordered occurrences on the first physical window with detached teacher scores. Source and condition, teacher-vector multiset, edge-role marginals and ordinary teacher targets were fixed. Across all 24 maps the scores ranged from +0.00607 to +0.02902, with median +0.02062. The nine full reassignments ranged from +0.00607 to +0.02866, with median +0.01678. The four anchor windows came from two articles; the finite ordering has no exchangeability assumption or population interpretation. [All assignments and ratios](field.json)

With scores in [0,1], the derivative of unit-delta Huber with respect to the student score is the signed residual, including at ±1. The λ=4 factor cancels division by the four occurrence count. For unique ordered edge roles 01,12,23, the coefficient vector is **a=(2,1,1)⊙(s−t)**. Let B be the ordinary gradient and Jₑ the gradient of one student score. The retained Gram of [B,J₀₁,J₁₂,J₂₃] gives ‖R‖²=Σₑaₑ²Hₑₑ+2Σ_{e<f} aₑa_fHₑf and B·R=ΣₑaₑH₀ₑ. Both are required for signed cosine and gradient scale. Repeating J₀₁ in an expanded Gram gives an exact null for the difference of the repeated columns. A synthetic semidefinite fixture also had nonzero residual coefficients with zero total gradient; its cosine remained undefined. Direct complex differentiation reproduced all 96 synthetic signed-dot/norm cases within 5.56e−16. [Synthetic/source checks](source_parity.json)

The original six scientific files and the CPU0 process receipt matched their declared digests. The four genuine matched cosines reproduced the earlier warm probe within 1.55e−8 absolute. The job took **49.859 s** with **2,836,029,440 bytes** peak committed memory. It performed zero optimizer updates or development evaluations. The frozen parameter vectors were reduced online, and the independent reviewer used the four returned Grams to reconstruct all statistics. The result concerns gradient correspondence on these fitting batches; a learning comparison would require its own endpoints. [CPU custody](custody.json) · [Signed independent decision](FIELD_REVIEW.json)

Reproduce the independent calculation with one CPU thread, NumPy and psutil.

```powershell
python -B workstreams/quantum_extensions/language_warm_teacher_identity_review/source_check.py
python -B workstreams/quantum_extensions/language_warm_teacher_identity_review/field.py --commit 043822603230d0141cc9ed166b3e53ca74cac868 --path handoff/language-minilm-v1/peer/w2-warm-teacher-id/native
python -B workstreams/quantum_extensions/language_warm_teacher_identity_review/custody.py
```
