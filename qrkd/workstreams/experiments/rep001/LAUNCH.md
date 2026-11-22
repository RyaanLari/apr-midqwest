# REP-001 execution launch and retained progress

On 2026-11-21 America/Chicago (2026-11-22 UTC), the one-GPU worker launched the frozen 92-trial train/development queue. Both ten-epoch teachers completed. Student arms started in the preregistered order with a live check of the cached objective. This handoff records execution and recovery while the queue is active.

## Live run

- Worktree `C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd`, branch `agents/experiments`.
- Execution source `6c9ff36b73c9133be59a3f54fd28a66ee87338a8`, frozen scientific registration `37bc1d2046666372964db1931c0e6165dd8b165b`.
- Corrected process ID `11980`, live [registry](../../../artifacts/rep-001-v1-queue/queue_status.json) and [supervisor log](../../../artifacts/rep-001-v1-queue/supervisor.log).
- Each trial’s `status.json` records the last atomically saved update, `epochs.json` retains counts, objective terms, timings and development metrics, and `checkpoint_latest.pt` contains recoverable model, optimizer, RNG and order state. The queue also keeps epoch checkpoints and fixed final model files.

The first supervisor (PID `18852`) exited 1 before loading training data due to an unspecified CUDA device ordinal. The failed [launch receipt](../../../artifacts/rep-001-v1-local/queue_status.json) and [log](../../../artifacts/rep-001-v1-local/supervisor.log) are retained. The correction passes `cuda:0` to the allocator, memory counters and checkpoint RNG interfaces. Both scientific configurations stayed fixed.

## Completed teachers

| Corpus | Optimizer updates | Train loop elapsed (s) | Development correct at epoch 10 | Full train correct in evaluation mode |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 8590 | 82.88 | 4919/5024 | 53964/54976 |
| CIFAR-10 | 7030 | 71.52 | 3442/5008 | 41120/44992 |

The real-data timing scout measured medians of 16.79 and 21.31 ms per warm synchronized batch for the MNIST and CIFAR-10 teachers, respectively. Actual train-loop times above include the full registered optimizer work, with separate development timing and final full train evaluation in the manifests. The first four MNIST RKD epochs used 23.1, 33.6, 32.1 and 28.5 seconds. This is an observed estimate of roughly five minutes per ten-epoch MNIST RKD arm under the current shared load. Full-QRKD and CIFAR student rates remain separate measurements.

The MNIST teacher cache contains 54,976 train examples, materialized once from fixed weights and views. A reversed train batch matched live logits and native features exactly. The first student’s positive-path comparison found zero error in all five loss values and a maximum student gradient difference of `1.49e-8`. CUDA warns about nondeterministic MNIST adaptive pooling backward. Official test data remains untouched.

## Continuation

Use the same output directory and exact pinned sources after the running process has exited. A stale `pause.request` marker needs to be cleared before continuing. The supervisor serializes access with an OS lock and recognizes completed trial manifests. The source-owned registration determines the remaining order.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 scripts/run_vision_trial.py --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --output artifacts/rep-001-v1-queue --mode all --wall-minutes 480 --stop-file artifacts/rep-001-v1-queue/pause.request
```

See the [launch index](launch.json) for the retained failed run and teacher hashes. Scientific comparison and independent review are pending.
