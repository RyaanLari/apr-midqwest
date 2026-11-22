# BASE-002 D1 development progress

The completed MNIST C01 and C02 fixed-dose searches put ordinary KD, exact dense R1, exact classical trig R1 and first-wire HS within 0.57 accuracy points of one another at their selected development settings. The two development seeds disagree on the C01 direction. The paired outcomes use 2,048 images per seed and the registered 128-update dose. Primary confirmation effects remain unmeasured.

| Search | Reference selected by the registered rule | Candidate selected by the registered rule | Seed 104729 candidate minus reference | Seed 104759 candidate minus reference | Mean change |
|---|---|---|---:|---:|---:|
| C01 fixed dose | KD slot 3, 469 and 457 correct | Dense R1 slot 0, 478 and 427 correct | +0.4395 pp | −1.4648 pp | −0.5127 pp |
| C02 fixed dose | Trig R1 slot 0, 478 and 427 correct | First-wire HS slot 2, 479 and 449 correct | +0.0488 pp | +1.0742 pp | +0.5615 pp |

The C01 selected arms share T=2 and the 0.5 teacher KL mixture. Dense R1 adds lambda 0.025 at scale one. The first-wire selected C02 slot uses lambda 0.4 at scale one. The dense and analytic trig R1 have identical correct counts for every paired run in the first three slots. A training-only FP64 batch gave maximum value and live-VJP discrepancies of 4.44×10⁻¹⁶ and 2.50×10⁻¹⁶. These are direct same-kernel checks in addition to the two-seed development scores. [Execution registration](../../../configs/experiments/base002_registration.json) · [MNIST selection audit](../base002/check_vision.py)

The fresh frozen teacher trained on all 8,192 released fit images for ten epochs, 5,120 total optimizer updates. Training CE went from 1.34923 to 0.141218, with 202.62 active wall seconds and 123.44 CPU seconds. Its final tensor SHA-256 is d762439a0201ffd41c07e1bbdcb02f950c33022f7131956a1bad8057edefe594. Every student's paired seed replay has the same initialization digest and ordered example and tuple tape. A 16-example R1 calibration update took 0.0771 seconds, before any development scoring. Measured per-job wall times include development and checkpoint costs.

The first fixed-dose invocation completed 44 durable trials and stopped on Windows WinError 5 while atomically replacing the aggregate summary. The individual trial receipts and optimizer checkpoints had completed. Commit 3e9d224 bounded the replace retry and added an exclusive output writer lock before restarting from the same queue. Recovery preserved the existing seeds, model and measured outcomes. Later descriptive runs and the separate equal-compute study use their own receipts. [Attempt ledger](../attempts/BASE-002_D1.json)

## WikiText-2 readiness

The v1 train-only CPU run used the pinned GPT-2 teacher, six-layer width-384 student, four windows, maximum context 128, exact whole-vocabulary losses, and one applied optimizer update. It processed 319 owned tokens in 36.5634 wall seconds and 19.0 process CPU seconds. Replicating that step rate over 127 updates projects to 4,643.55 seconds of model work per slot. CPU4 and MNIST CPU3 are on distinct physical cores. Other host work was active and the single observation gives a rough rate.

The source audit subsequently detected surplus boundaries in WikiText article parsing. The observed CPU run is retained under its v1 identities. The GPU driver requires the exact approved corrected corpus manifest SHA and verifies that its calibration and scored runs share device, release, model revision, seeds and schedules. The synthetic independent padded-row evaluator covered 13 exact next-token owners and differed from the accepted SPEC scorer by 2.22×10⁻¹⁰ nats per token. The resume fixture pauses after one optimizer update. Restarted and uninterrupted four-step runs produced the same parameter SHA, exact token metrics and ten scored development tokens. The OS writer lock rejected the competing fixture writer. [GPU submission](../base002/GPU_SUBMISSION.md)

The v1 workload had 924,569 eligible fit targets across 260 physical documents and 129,276 development targets over 2,006 windows. Recompute counts and schedules on the approved full-article release before GPU calibration. The GTX block starts with a train-only representative calibration and the first 24 fixed-dose arm/seed jobs. Capacity beyond that block remains subject to actual fit and development timing.

## Evidence and access

The evidence index names the frozen code, dataset identities, raw locations, physical scope and replay command. Published interpretation is limited to development under this registered architecture, dose and device. [Interim evidence index](../../../research/evidence/BASE-002_D1-MNIST-primary.json)

## Corrected language GPU block in progress

The approved whole-article fit release has 256 documents, 256 distinct source groups and 973,782 usable next-token targets. The held-fixed development split has 32 source articles and 129,276 exact targets over 2,006 windows. The first paired seed consumes 32,812 targets, the second 32,805, both in 127 updates. These schedules were checked before scoring. [Pinned GPU input and tapes](../../../configs/experiments/base002_gpu_submission.json)

On the GTX 1650, one real dense R1 update over four v2 fit windows applied successfully. It processed 319 targets in 3.18943 wall seconds and used 954,097,152 peak allocator bytes. The elapsed step implies a 405.06-second training-only projection per 127-step trial, before observing steady-state speed or charging development or checkpoints. The GPU first block includes calibration and runs for up to 90 minutes. The 24 registered C01 jobs remain in their prospective order. A budget pause retains the original optimizer and exact seed and data tape for continuation. [Train calibration receipt index](../../../research/evidence/BASE-002_D1-W2-v2-calibration.json)
