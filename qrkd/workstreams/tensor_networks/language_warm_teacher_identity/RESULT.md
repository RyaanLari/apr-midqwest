# The effect of teacher correspondence on the warmed R1 gradient

The true teacher assignment ranked **4th of 24** on mean signed cosine with the ordinary distillation gradient, at **0.026793**. Eight of nine complete teacher reassignments scored below it. The remaining complete reassignment scored 0.028658. All four window-level cosines were positive under the true assignment. The same sign pattern occurred under nine of the other 23 assignments, including two full derangements. Across these windows, true correspondence raised mean alignment relative to the average derangement by 0.009623. Four positive signs alone did little to identify the correct teacher.

| Teacher assignments | Count | Minimum mean cosine | Median | Mean | Maximum |
|---|---:|---:|---:|---:|---:|
| All one-to-one assignments | 24 | 0.006073 | 0.020617 | 0.019575 | 0.029021 |
| All four teacher vectors reassigned | 9 | 0.006073 | 0.016778 | 0.017170 | 0.028658 |
| True correspondence | 1 | 0.026793 | 0.026793 | 0.026793 | 0.026793 |

Every assignment had a positive mean and every cosine was defined. Using the registered 10⁻⁹ tie tolerance, the identity occupied rank 4 alone. The strict best matched two of four origins. The highest-ranking full derangement reversed the teacher origins across the four windows.

| Fitting B4 | Owned predictors for ordinary loss | Ordinary gradient L2 | Correct R1 gradient L2 | Correct R1 / ordinary L2 | Correct signed cosine | Deranged / correct R1 L2, min–max |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 256 | 1.524206 | 0.180990 | 0.118744 | 0.067633 | 0.152–1.903 |
| 129 | 293 | 1.436935 | 0.010714 | 0.007456 | 0.003875 | 2.558–5.553 |
| 130 | 256 | 1.609689 | 0.162609 | 0.101019 | 0.020634 | 0.283–0.595 |
| 131 | 256 | 1.511183 | 0.036640 | 0.024246 | 0.015028 | 0.089–0.802 |

For every permutation, the study moved whole detached teacher edge-target vectors among the same four fitting windows. Each of the three target roles kept its distribution and the native repeated first edge kept its double weight. Student pairs, student features, ordinary distillation targets, seed 209837, and the 30,339,456 unique student parameters remained fixed at the ordinary KD step-127 checkpoint. Windows 128–129 begin in one training article and 130–131 in a second. The four fitting batches share a single model state. The exhaustive enumeration describes this finite set. It does not estimate a population effect or test student learning.

The change in relative gradient size matters for interpreting this control. On batch 129 all nine full derangements produced a gradient at least 2.558 times the correct teacher’s gradient. On batch 130 all nine gave less than 0.595 times its norm. A randomized-teacher training comparison would therefore alter both direction and effective strength even with identical loss weight and edge histograms. This diagnostic measures the two changes at the frozen state.

## Numerical and execution evidence

The fit-only native calculation used three distinct student kernel Jacobians and the ordinary gradient over all four physical windows. λ4 times the four-occurrence mean Huber gave signed coefficients `(2,1,1) × (student − detached teacher)`. Four FP64 Gram matrices of native FP32 parameter gradients sufficed to reconstruct all 96 signed window–assignment cells. Each Gram was positive definite over its four distinct directions, with minimum eigenvalues from 0.000343 to 0.023029. Repeating the first edge gave an exact signed null direction. Reconstructed ordinary gradient lengths matched historical measurements exactly, and the original R1 lengths and cosines matched within 3.30 × 10⁻⁸ relative and 1.55 × 10⁻⁸ absolute, respectively. [Four Grams](gram.json) · [Complete assignment table](permutation.json) · [Numerical reconciliation and inventory](received.json)

Source `3e56bed815446238871e9485954eeffe118dd09d` ran against the original checkpoint archive SHA-256 `d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614`. The CPU0 Job ran from 13:04:16.569625 to 13:05:06.427785 UTC with one numerical thread, PID 46340, 49.859 s elapsed and 2,836,029,440 bytes peak committed job-tree memory. The prior measured GPU job ended at 12:56:12 UTC. The source performed zero optimizer updates and zero development evaluations, left CUDA uninitialized and verified the checkpoint file had its original digest at exit. These timings cover the complete diagnostic process on its host. [Frozen fitting protocol](PROTOCOL.md) · [Remote handoff and synthetic checks](HANDOFF.md)

The portable native return is `043822603230d0141cc9ed166b3e53ca74cac868:handoff/language-minilm-v1/peer/w2-warm-teacher-id/`. The Gram and permutation file SHA-256 digests are `d02f2621dedf55678b62a82477bcbf079a9e1b19d108597d12f01326de2f72f4` and `46cec9062394e8c90202ef238cddd1da9f002f66b686807cdbe95c7257507c63`. The receiver reconciles the complete native file inventories, exact historical four batch hashes, checkpoint digest before/after, parameter count, signed source hashes, actual process identity and budget. Replay from the campaign Git repository with NumPy available:

```text
python -B workstreams/tensor_networks/language_warm_teacher_identity/receive.py 043822603230d0141cc9ed166b3e53ca74cac868
```

Independent prelaunch source and direct complex-step signed-gradient check `8836c52a88ea5cbc81693e441d2d2ce3bbc7775a:workstreams/quantum_extensions/language_warm_teacher_identity_review/SOURCE_REVIEW.json`. The preregistration preceded exposure to the subsequent suffix outcome. The frozen capture and synthetic verification also preceded this investigator's exposure. No suffix scores enter these calculations.

Independent field review `c513dc7ff11ca62273e86d173fcfff16b4a16f95:workstreams/quantum_extensions/language_warm_teacher_identity_review/FIELD_REVIEW.json`, SHA-256 `126834af29785a9c4b0ccf502f700b87ba3458b5893d122dfb6138eddf183cdd`. The reviewer independently recovered all 96 assignment/window measurements, the identity rank and derangement contrast, the historical aligned-gradient residuals and the process resource figures.
