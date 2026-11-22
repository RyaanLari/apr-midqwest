# REP-001 first paired vision block and GPU interleave

November 22, 2026 UTC. The first seed (327061) finished all six registered teacher-distilled RKD/full-R1/full-R2 student arms over MNIST and CIFAR-10. Each arm used ten epochs with the same seed-level initialization, data, frozen teacher, optimizer and matched example/pair order on a GTX 1650 Max-Q. The exact source and configuration receipts name the original queue. [Launch and protocol](LAUNCH.md) · [Paired numerical receipt](../../../artifacts/rep-001-v1-queue/first-seed-paired-receipt.json)

| Dataset | Arm | Development correct | Accuracy (%) | Mean NLL | Trial wall (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| mnist | rkd | 4718/5024 | 93.909 | 0.182201 | 281.14 |
| mnist | qrkd_full_r1 | 4735/5024 | 94.248 | 0.181659 | 708.27 |
| mnist | qrkd_full_r2 | 4537/5024 | 90.307 | 0.321764 | 890.99 |
| cifar10 | rkd | 3565/5008 | 71.186 | 0.920080 | 224.86 |
| cifar10 | qrkd_full_r1 | 3548/5008 | 70.847 | 0.903603 | 734.96 |
| cifar10 | qrkd_full_r2 | 3548/5008 | 70.847 | 0.875575 | 998.57 |

R1 added 17 correct predictions relative to RKD on MNIST and lost 17 on CIFAR-10. R2 lost 181 on MNIST and 17 on CIFAR-10, with lower mean NLL on CIFAR-10 and higher NLL on MNIST. All ten cumulative batch and tuple hashes, checkpoint artifacts and pairing invariants verified. The schedule replay used independently enumerated pair and triplet populations. These are development endpoints for a single paired seed. The randomized repeat seed blocks and official-test release remain pending. [Independent draw replay](../../../artifacts/rep-001-v1-queue/first-seed-independent-schedule-replay.json)

All four fidelity jobs had succeeded before the upper-level stop marker. PID 11980 exited 0 in 4,034.421 seconds. The next registered job, MNIST scratch, checkpointed at step 99 during that exit. The bridge copied its original checkpoint and process receipt before acquiring the GPU. A first bridge invocation hit the Windows process-exit transition and launched no CUDA work. The succeeding bridge keeps the verified partial checkpoint and starts REP again from the same queue and original remaining wall budget. [Frozen stop record](../../../artifacts/rep001-base002-v2-interleave-02/queue_status.json) · [Retained startup failure](../../../artifacts/rep001-base002-v2-interleave-01/failed-start.json) · [Stage journal](../../../artifacts/rep001-base002-v2-interleave-02/interleave.json)

The corrected whole-article WikiText-2 calibration used the same frozen BASE runtime as Stage 1. It finished one applied B4×128 update with 319 owned targets in 3.1894 synchronized seconds, 100.02 targets/s and 954,097,152 peak allocated CUDA bytes. The 405.06-second update-only projection per 127-update trial excludes the real development scoring overhead and is a calibration estimate. The process spent 39.95 seconds including setup. PID 19856 then began the frozen C01 order inside the same 90-minute window. The calibration read training examples only. [Calibration](../../../artifacts/rep001-base002-v2-interleave-02/language-calibration/training-only-calibration.json) · [Machine-readable handoff](first-block.json)
