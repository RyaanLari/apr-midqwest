# GEOM-001 G2 — paired MNIST geometry development

Dated 2026-11-22 UTC. Experiments workstream, C04. G2 asks whether changing one factor of the selected C01 fidelity loss changes student performance at a common training dose. The 18 trained arms use two development seeds, with 128 optimizer updates per arm and 2,048 development examples per seed. [G1 report](GEOM-001_G1.md) · [G2 protocol](../../../research/protocols/GEOM-001-G2.md)

## Matched setup and checks

The six C01 R1 slots earned 905, 794, 548, 850, 545 and 507 summed correct predictions across their two development seeds. Slot 0 won, with T=2, KD mixture .5, fidelity weight .025 and input scale 1. Both native replays matched the corresponding C01 model tensor hash and full development record exactly. Comparing the native objective with the geometry adapter on the first training batch gave zero loss difference and a maximum student parameter-gradient error of 3.73e-9. Both seed-level initialization and update schedules matched the original C01 receipts. [Resolved selection](../../../artifacts/geom001-g2-p1-r2/resolved_selection.json)

Each training arm held fixed the fitted ten-epoch teacher, official-train subset, student initialization, Adam settings and image order. The native R1 relation uses four-image groups, the shared 12×4×4 post-ReLU spatial tap, a fixed coordinate denominator √192, eight ordered group pairs from the registered draw and mean Huber with δ=1. The 16-pair arm retains the eight-pair prefix and appends the lexicographic remainder. The earlier tap and pooled variant can change the feature width, while the coordinate denominator is held fixed. The permutation control changes only the teacher group identities used by the relation. [Machine-readable evidence](../../../research/evidence/GEOM-001-G2.json)

## Development endpoints

Columns list seeds 104729 and 104759 in that order. The contrast is base minus replacement. Positive points favor the base. Ratios are medians over authentic bank validation batches of the weighted relation gradient norm divided by the task-plus-KD gradient norm, evaluated at the corresponding hidden tap.

| Arm | Correct / 2,048 per seed | NLL per example | Base minus arm, correct | Mean contrast (points) | Bank gradient ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| C01 R1 base | 478 / 427 | 2.116086 / 2.032341 | +0 / +0 | +0.000 | 8.5e-06 |
| Earlier down4 tap | 453 / 443 | 2.114758 / 2.026505 | +25 / -16 | +0.220 | 1.28e-07 |
| 2×2 mean pooling | 460 / 457 | 2.115415 / 2.025079 | +18 / -30 | -0.293 | 8.59e-08 |
| Row L2 normalization | 469 / 457 | 2.115107 / 2.025077 | +9 / -30 | -0.513 | 3.53e-08 |
| 16 ordered pairs | 484 / 445 | 2.112650 / 2.033543 | -6 / -18 | -0.586 | 1.31e-05 |
| Relation weight .1 | 349 / 445 | 2.184129 / 2.026788 | +129 / -18 | +2.710 | 3.4e-05 |
| Input scale 2 | 399 / 451 | 2.221584 / 2.029114 | +79 / -24 | +1.343 | 0.000132 |
| Whole-group teacher permutation | 474 / 441 | 2.112689 / 2.029211 | +4 / -14 | -0.244 | 8.48e-06 |
| Matched KD anchor | 469 / 457 | 2.115107 / 2.025077 | +9 / -30 | -0.513 | — |

All eight relation settings passed 20 of 20 bank liveness checks, with median task-gradient cosines from −7.2e-5 to .0107. Sixteen tuples increased development counts at both seeds by 6 and 18. Its NLL improved at one seed and rose at the other. The layer, pooling, normalization and weight contrasts changed sign by seed. The λ=.1 replacement had −129 correct at the first seed and +18 at the second. A stronger bank gradient under input scale 2 or λ=.1 did not reliably yield better development accuracy. The bank measures local gradients at historical checkpoints. The controlled training changes support a scoped comparison of interventions, without identifying the bank ratios as causes of endpoint performance. [Bank measurements](../../../artifacts/geom001-g2-p1-r2/rebased_bank_screen.json) · [All training endpoints](../../../artifacts/geom001-g2-p1-r2/metrics.json)

The comparison remains conditional on C01 selection, one corpus, two development seeds and this update horizon. The base and replacement levels are recorded for the eight-seed MNIST confirmation recipe. Language geometry, independent review and protected-lane scores remain pending. [Confirmation candidate submission](../../../configs/experiments/geom001_c04_mnist_submission_v1.json)

## Execution and replay

Runs used one logical CPU, no GPU and no official-test access. PID 25376 exited 0 after 231.14 s wall and 131.67 s process CPU. Windows peak working set was 519,114,752 bytes. All 43 manifest-declared artifact SHA-256 hashes verified. The earlier PID 22484 exited 1 after comparing a tensor-state fingerprint to checkpoint-file bytes. The correction validated the two digests separately with no change to the training, screening or selection rules. [Successful manifest](../../../artifacts/geom001-g2-p1-r2/manifest.json) · [Failed startup manifest](../../../artifacts/geom001-g2-p1/manifest.json)

The runner source correction is d3827e2f13d4beb33b6f45d84e4517b2b4a24ea7. The successful receipt captured HEAD bda041fa611a680a80bbe00d5a8ba7bfb0e829a6, which added a separate REP receipt helper. The runner sources were unchanged from the correction. The shared BASE source is b46a14ca59488d0dfb6017f636fe8ac3f4666dfb, and the frozen script verifies its five file digests before loading them. Replay in the assigned checkout, using a fresh output directory and the same twelve input receipts and teacher checkpoint.

```powershell
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 scripts/run_geometry_p1.py --config configs/experiments/geom001_g1.json --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --ledger C:/Users/Ryaan/Desktop/qrkd/artifacts/proto001-group-ledger-v1/vision/mnist.selected.json --train001 C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-fixed --bank C:/Users/Ryaan/Desktop/qrkd/artifacts/BANK-001-B1-MNIST-20261122 --baseline C:/Users/Ryaan/.codex/worktrees/qrkd-classical-baselines/qrkd/artifacts/base002-vision-d1-20261122 --logical-cpu 5 --output artifacts/geom001-g2-replay
```
