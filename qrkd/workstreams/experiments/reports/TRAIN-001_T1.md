# TRAIN-001 T1 — Controlled distillation and exact restart on MNIST

Executed 2026-11-21 America/Chicago (2026-11-22 UTC), for A02, A03 and A04. Seven matched switches changed real student updates by the amount predicted from each isolated gradient. An eight-step CPU run and fresh restart at step four ended with exactly equal student, optimizer, RNG and batch-order state. The frozen teacher stayed fixed. A separate CUDA run completed two steps and saved a checkpoint.

## Frozen inputs and losses

The [protocol](../../../research/protocols/TRAIN-001-v1.json) and [CPU configuration](../../../configs/experiments/train_001_mnist.json) were committed before execution at `eee306b603740140d8094e69a081bc2f35a72c6c`, with corrected execution at `96e641bdcb97dd0c756e15ec3da39b72352d180e`. The retained official MNIST train arrays were verified against the [data inventory](../../../research/evidence/vision-verified/MNIST.json). A dedicated seed selected 256 optimization examples and 64 separate development examples from the official train partition. Every image was divided by 255 with no augmentation. The final test samples were unopened and unscored by this run. All actual IDs are in the [dataset receipt](../../../artifacts/train-001-t1-mnist-fixed/dataset.json).

The [vision module](../../../src/qrkd/vision_models.py) defines the 6,690-parameter teacher and 1,725-parameter student, both with a 12×4×4 native tap. The warm teacher completed 24 supervised Adam steps on genuine train images, then the runner cleared gradients, switched to eval and froze parameters. It uses the pinned compact topology and was trained for this diagnostic. The full run retained its checkpoint with SHA-256 `a3fb51f5809cc3704ff43c3da25f734f4a72211fa5315f6d157667bb2e1099db`. Its development accuracy was 10 of 64, so it provides no converged-teacher benchmark.

The student used mean supervised CE, temperature-2 T²-scaled output KL, normalized RKD distance, angle cosine RKD and revised two-repetition fidelity. Loss weights were 0.5, 0.5, 0.1, 0.1 and 0.1, respectively, applied once. Each batch used 16 aligned images. RKD sampled explicit ordered distinct pairs and triplets on image identities. The quantum relation sampled eight ordered pairs from four semantic groups of four images and aligned dense scalars against detached teacher targets. Huber delta was one, with a mean over the recorded tuple list. These choices implement BASE-001-v1, SPEC-001-S1 and REF-001-v1 under the frozen TRAIN configuration.

## Gradient and update controls

For each switch, the student copies used the exact same real batch, relation tuples and initial weights. The background SGD step was shared with the loss-off control. Each live on-minus-off change was compared elementwise to the scaled isolated gradient.

| Term | Isolated gradient norm | On-minus-off update norm | Maximum update error |
| --- | ---: | ---: | ---: |
| task | 0.799078 | 0.0229335 | 1.692e-16 |
| output_kd | 0.480532 | 0.0124458 | 1.789e-16 |
| rkd_distance | 0.169239 | 0.0034356 | 1.773e-16 |
| rkd_angle | 0.244437 | 0.0053043 | 1.458e-16 |
| fidelity_r1 | 1.905116 | 0.0306724 | 2.004e-16 |
| fidelity_r2 | 0.552307 | 0.0088921 | 1.586e-16 |
| projected_r1 | 3.049374 | 0.0490949 | 9.888e-17 |

A forward-identical detached R2 relation with `requires_grad=True` gave exactly the weight-off update. The frozen teacher received no gradient in the corrected run. The SPEC-002 bridge passed a masked three-token scoring check with indexed unshifted logits and unequal documents. The grouped training, language evaluator, classical baseline and dense finite-check suite passed all 30 tests.

## Trajectory and recovery

| Student step | Development correct | Total classification NLL | Mean NLL |
| ---: | ---: | ---: | ---: |
| 0 | 12/64 | 147.816582 | 2.309634 |
| 4 | 9/64 | 147.223953 | 2.300374 |
| 8 | 10/64 | 147.218311 | 2.300286 |

This is one small trajectory for training plumbing. The step-zero, step-four and step-eight [checkpoints](../../../artifacts/train-001-t1-mnist-fixed/checkpoints.jsonl) are intended inputs for BANK-001. Each contains the model, Adam state, CPU/Python/relevant CUDA RNGs, pair RNG, batch-order generator and cursor. The separate continuation reproduced steps 5–8 IDs, draw lists, losses and backend metadata exactly. Its final decoded model, Adam, RNG, batch-order state and development result were bitwise equal to the uninterrupted state. Serialization hashes differ between process checkpoints. The common final parameter fingerprint is `0e438d15198fedf6e3d14d927d7f6cdfb784ab57f37104d805ce142e2480eec5`. [Comparison receipt](../../../artifacts/train-001-t1-mnist-resume/comparison.json)

The first CPU attempt (PID 4076, exit 1) preserved all eight steps and passed the isolated controls. Its post-run invariant found stale gradients from warm teacher training even though the teacher fingerprint was unchanged. The corrected commit explicitly clears those buffers at the freeze boundary and adds a regression test. The corrected primary (PID 16472) and resumed process (PID 3676) both exited 0, with matching teacher fingerprints and no gradient buffers after freezing. All attempts remain recorded.

## Resources and replay

CPU primary elapsed time after startup was 4.801 s, with 3.156 s process CPU and 548,196,352 bytes peak resident working set. The single GTX 1650 Max-Q CUDA probe (PID 3324) reused that teacher checkpoint and exited 0 at its registered stop, step 2. Synchronized steps took 1.131 and 0.144 s. Peak Torch GPU allocation and reservation were 70,358,528 and 73,400,320 bytes, respectively, after initialization. CUDA warned about nondeterministic adaptive-pooling backward. The exact restart claim is for the CPU run. No jobs remain active.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 scripts/run_distillation.py run --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --config configs/experiments/train_001_mnist.json --device cpu --output artifacts/train-001-t1-audit
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 scripts/run_distillation.py run --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --config configs/experiments/train_001_mnist.json --device cpu --resume artifacts/train-001-t1-audit/student_000004.pt --output artifacts/train-001-t1-audit-resume
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 workstreams/experiments/train001/compare_runs.py --uninterrupted artifacts/train-001-t1-audit --resumed artifacts/train-001-t1-audit-resume --output artifacts/train-001-t1-audit-resume/comparison.json
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 scripts/run_distillation.py run --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --config configs/experiments/train_001_mnist_cuda.json --device cuda --teacher-checkpoint artifacts/train-001-t1-audit/teacher.pt --stop-step 2 --output artifacts/train-001-t1-audit-cuda
```

The [evidence index](../../../research/evidence/TRAIN-001_T1.json) names the four raw directories and all artifact hashes. Independent review is pending. The language training path is supplied separately within TRAIN-001, and model-scale reproduction and comparative learning remain downstream work.
