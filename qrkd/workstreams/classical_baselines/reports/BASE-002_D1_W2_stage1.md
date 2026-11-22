# BASE-002 D1 WikiText-2 first GPU block

2026-11-22 UTC. The first corrected WikiText-2 GPU block completed 11 of the 24 registered C01 fixed-dose jobs and paused the 12th after update 84. The auditor rehashed all 11 terminal model archives, checked the seed-specific fit schedules and every development document denominator, and loaded the paused model, optimizer and AMP scaler. The registered selection rule has no selected configuration while the remaining grid is incomplete. [Exact submission](../../../configs/experiments/base002_gpu_submission.json) · [Evidence index](../../../research/evidence/BASE-002_D1-W2-v2-stage1.json)

All complete checkpoints used 127 applied updates, 32,812 training targets for seed 104729 or 32,805 for seed 104759, and the same 129,276 ordered development targets. The study used the corrected whole-article release and the pinned de70cf1 runner on the GTX 1650 Max-Q. The complete fixed-dose slot pairs below come from the frozen menu. The exact deployment dataset and owner identities were preserved.

| C01 registered slot | Ordinary KD mean NLL | Dense R1 mean NLL | R1 minus KD, nats per token |
|---|---:|---:|---:|
| 0 | 8.20206807 | 8.27124883 | +0.06918076 |
| 1 | 8.18348216 | 8.27118504 | +0.08770288 |

Each slot uses its own registered ordinary-KD temperature and mixture. Dense R1 keeps its T=2, β=0.5 base and adds the registered relation weight. These observations compare the complete named recipes within the two finished slots. They do not isolate the relation term or select a winner. Slot 2 has both ordinary-KD results and one completed R1 result. The R1 result for its second seed remains incomplete. The raw audit retains all eleven scores, costs and model identities. [First-pair archive verification](../../../research/evidence/BASE-002_D1-W2-v2-first-pair.json)

The inner measured wall consists of 5,068.229 seconds for terminal trials, 274.507 seconds for the paused attempt and 45.630 seconds of common preparation. The supervisor measured 39.953 seconds for its calibration child and 5,384.938 seconds for its C01 child. These recorded outer durations total 5,424.891 seconds, 24.891 seconds above the 90-minute administrative allocation. The pause completed at an optimizer and checkpoint boundary. Outer durations include process startup and supervision overhead absent from the inner training clock. The GPU supervisor then resumed the existing REP-001 vision queue.

## Exact continuation

The original study and calibration remain in the experiments worktree under artifacts/rep001-base002-v2-interleave-02, with developer-authorized execution on the same device. The paused job is dense R1 slot 2, seed 104759. Its retained checkpoint contains 84 applied updates and 21,715 owned training targets. It needs 43 additional updates and 11,090 targets on the same schedule before its development pass. The checkpoint hash is 0982649d646c8266a6ad8c6ffe81217a846d05ab546512adbfbe75ae3b4f4634.

The paused archive, its progress through step 84, supervisor boundary, and independent audit were copied into an immutable worker snapshot before continued training can replace the canonical latest checkpoint. The eleven completed job files already have individual verified hashes in the independent audit. Resume the original ordered command with its same output and calibration directories, corrected release manifest, CUDA snapshot, and 13 remaining terminal receipts. Use a new explicitly authorized administrative wall window. The first 11 jobs and earlier partial charge remain recorded. C02, the descriptive queue, and the distinct compute-budget study still await their allocations. [Reproducible launch](../base002/GPU_SUBMISSION.md) · [Current study handoff](../base002/HANDOFF.md)
