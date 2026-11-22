# Experiments handoff

## SPEC-002 L1

- The delegated A04 evaluator and protocol passed both CPU launches and await independent review.
- Native thread `01a20188-8adf-7962-964e-10b5ba767bea`, experiments role `gpt-6.2-sol/high`.
- Assigned worktree `C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd`, branch `agents/experiments`, task base `95bd6b94298e27bc6fa4246e04c847c4b06decde`. Clean workload commit `3894f503089a95ff965d90342ddb8caef4eb6ca2`. The result commit contains this handoff.
- [Task report](reports/SPEC-002_L1.md), [evidence index](../../research/evidence/SPEC-002_L1.json), [attempt record](attempts/SPEC-002_L1.json).
- Raw directories `artifacts/spec-002-l1-known-answers` and `artifacts/spec-002-l1-replay` in the worker tree and canonical checkout. All eight file hashes match the evidence index.
- Both model-free runs passed 13 known-answer tests and exited 0. The result SHA-256 matched in replay. The focused 46-test grouped suite also passed.
- No active jobs, training, or final holdout access. An adapter must follow the row’s declared attention and token semantics. Real language data and author behavior remain open.
- Next relevant DAG work is independent review and EVAL-001 after REF-001 and SPEC-002 acceptance. TRAIN-001 also requires SPEC-001, BASE-001 and EXP-001.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 workstreams/experiments/check_language_eval.py --output artifacts/spec-002-l1-review
```

## EXP-001 X1

The canonical copy was verified against all 28 indexed file hashes. See the [task report](reports/EXP-001_X1.md) and [evidence index](../../research/evidence/EXP-001_X1.json) for the CPU smoke, exact replay, and retained failure control.

## GEOM-001 and active REP-001 queue

- GEOM G2 completed at worker report commit c84aa254ded4c498d201850b96e09c115253df26. PID 25376 exited 0. The earlier provenance comparison stopped PID 22484 with exit 1. Both canonical manifests and all 43 successful artifact hashes were verified.
- [GEOM report and replay](reports/GEOM-001_G2.md) · [Attempt record](attempts/GEOM-001_G2.json) · [P1 MNIST C04 candidate recipe](../../configs/experiments/geom001_c04_mnist_submission_v1.json)
- Task acceptance requires independent review. The recipe freezes exact treatments and the eight confirmation seeds before release. Language geometry and protected scoring remain open.
- REP PID 11980 remains the sole GPU trainer. The original ten-epoch queue and active checkpoint paths are in the [live launch handoff](rep001/LAUNCH.md). All first-seed MNIST arms and CIFAR RKD/R1 finished. The CIFAR R2 endpoint is the last of the four full-fidelity arms required for the planned pause.
- The BASE-002 WikiText-2 interleave requires the coordinator-approved v2 whole-article release. The staged language source is the clean de70cf1dd6c0f57ef59455a8eefe5c493c5d722e checkout under the experiments artifacts directory. Use the [endpoint gate](rep001/first_block.py) and [bounded bridge](rep001/gpu_interleave.py) only after that release. The bridge preserves the prior supervisor and any partial trial bytes, runs one train-only calibration plus up to 24 frozen C01 jobs within the shared 90-minute allocation, then resumes unchanged REP at its stored checkpoint with the remaining original 480-minute budget.

## SHOT-001 S1 and GPU handoff

- S1 work ran clean at fb2f3f86ea548be63fd974897e19d9adc5bf3977, one logical CPU. Report and candidate recipe at 1ded854925e293c4fae72b1a84e60912270283cb. All raw, first-failure and analysis copy digests verified under canonical artifacts. No physical shots, protected-lane access, or GPU use from S1.
- [Replay and outcome](reports/SHOT-001_S1.md) · [Attempt record](attempts/SHOT-001_S1.json) · [SHOT-002 candidate submission](../../configs/experiments/shot001_s2_candidate_submission.json). Independent review remains pending. SHOT-002 additionally requires the APX-002 acceptance and a task allocation.
- REP PID 11980 exited 0 after the first paired block, and the next MNIST scratch job stopped at update 99. [First paired development packet](rep001/FIRST_BLOCK.md)
- Corrected v2 BASE language calibration PID 22788 exited 0. C01 supervisor PID 19856 remains the sole GPU trainer in session 48981, stage journal at artifacts/rep001-base002-v2-interleave-02/interleave.json. The first known terminal trial trained on 32,812 registered targets and scored the separate 129,276 development targets. The bridge will preserve the C01 boundary and then resume unchanged REP from the existing queue. The old GPU bridge failed before CUDA launch and its receipt remains beside the new run.

## SHOT-002 T1 and continued GPU custody

- Both SHOT-002 domains exited 0 and all copied files, paired reductions, and the plot verify under canonical artifacts. [Replay](reports/SHOT-002_T1.md) · [Exact configuration and evidence](../../research/evidence/SHOT-002-T1.json). Production evidence commit 85288823fa83a81ef50bcd3f62ee4e254a1c38b7. Independent reproduction review 53dc24d1a8f1a3cb65c787836b1f7e4c8616c9a0 verified the frozen dose contrasts and replay subset.
- REP actual writer PID 23688 resumed at update 99 following the first BASE interleave. First-epoch identity, 760 continued draw fingerprints, and all Adam counters matched the independent witness.
- Current standby sole-owner observer PID 12680 uses the original REP clock and controlled continuation. The next checkpoint and BASE launch occur at the fixed elapsed-work boundary. [Exact PIDs, commands, locks and journal](rep001/CUSTODY.md)

## GEOM-001 WikiText-2 continuation

- All fit-only proofs completed at 18c7583, with exact C01 tape IDs, public teacher bytes and native six-layer width384 student. The source gate at 5091a15 preserved native C01 ranking and withholds access while any of the 24 terminal records is missing. The production, calibration and resolve entry points are committed. [Exact commands and pending causal dependency](geom_language/HANDOFF.md)
- The fit bank and blind terminal-check directories have named manifests in [GEOM W2 evidence](../../research/evidence/GEOM-001-W2-V1.json). Physics source, register, seeds and fit-only timing were frozen before a C01 winner can be read.
- GPU custody remains active in the existing registered rotation, with no GEOM CUDA launch. [Current observer and locks](rep001/CUSTODY.md)
