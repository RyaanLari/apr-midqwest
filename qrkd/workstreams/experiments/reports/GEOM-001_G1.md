# GEOM-001 G1 — Authentic MNIST geometry and short causal ablations

Screen and short-training evidence collected 2026-11-22 UTC for C04. The bank showed that input geometry changes the magnitude of the relation gradient. The nine matched 16-step training arms scored within two correct predictions of each other on the 2,048-image development set. The shared-teacher 128-step P1 trajectories and confirmation remain subsequent stages.

## Frozen methods

The [G1 registration](../../../research/protocols/GEOM-001-G1.md) was committed at `ecf1aa5dd1ce216ed4fe511c9997a042146c7ec4` before loading activations. Dataset access was restricted to the verified official-train IDX arrays and authorized P1 training/development selections. The original [BANK-001-B1](../../../research/protocols/BANK-001-B1.md) fit-0 and validation-0/4 cells were read through its validated purpose interface. The screen kept 32 fit rows and 160 validation rows. The same validation rows were evaluated at both checkpoints. All 22 batches had 16 images. Retained row keys, authorization lanes, pair draws and dropped tails permit exact reconstruction.

The native `trunk.relu3` capture matched the bank exactly. We also extracted `trunk.down4` from both actual models and obtained the gradient of `0.5 CE + 0.5 T² KL` with `T=2` through each student tap. Relation gradients were computed in float64 on those authentic features. The base groups four images at a time, uses raw late CHW rows, divides by the fixed square root of 192, and trains with a mean Huber loss on eight sampled ordered group pairs at lambda 0.1. All matched rows and controls use dense four-wire R1.

The short training arms used shared seed 104729, common initialization and full batch/draw schedule identities, a 32-update fit-only teacher, and 16 Adam updates. Each intervention replaced one factor. The shuffled arm permuted the entire teacher group identity consistently across its sampled pairs. The L2 normalization, pooling and earlier tap alter amplitude or feature dimension, which can change the effective physical angles even at unchanged nominal input scale. Pair-count effects include variation in the proportion of self pairs.

## Measured screen and short development endpoints

| Setting | Live validation batches | Median weighted relation gradient norm | Median relation to CE/KD gradient norm ratio | Median gradient cosine | Dev correct | Dev NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 20/20 | 6.622e-6 | 3.399e-5 | -7.156e-5 | 219/2048 | 2.3033386 |
| layer | 20/20 | 9.118e-8 | 5.127e-7 | 7.952e-4 | 219/2048 | 2.3033283 |
| pooling | 20/20 | 6.837e-8 | 3.438e-7 | 1.066e-2 | 219/2048 | 2.3033284 |
| normalization | 20/20 | 2.675e-8 | 1.413e-7 | 9.722e-4 | 219/2048 | 2.3033282 |
| pair_count | 20/20 | 9.538e-6 | 5.235e-5 | -9.026e-7 | 220/2048 | 2.3030567 |
| loss_weight | 20/20 | 1.656e-6 | 8.498e-6 | -7.156e-5 | 219/2048 | 2.3033329 |
| input_scale | 20/20 | 1.032e-4 | 5.296e-4 | -5.402e-5 | 221/2048 | 2.3035985 |
| correspondence | 20/20 | 6.604e-6 | 3.390e-5 | -3.403e-5 | 219/2048 | 2.3033386 |
| KD anchor | — | — | — | — | 219/2048 | 2.3033282 |

All registered relation variants passed the 80% gradient-liveness rule. Earlier/native tap choice, 2×2 pooling and per-row L2 normalization each substantially reduced the median ratio in these registered settings. Scaling the inputs by two raised it, while reducing the loss coefficient from 0.1 to 0.025 divided the norm by four. Those are measured gradient effects under a common bank construction. Small median cosine and matched weak early learning do not adjudicate which geometry improves training. The short results cover a single initialization and a low-dose teacher, with no statistical uncertainty estimate.

## Provenance and next stage

The [screen manifest](../../../artifacts/geom001-g1-screen/manifest.json) reports PID 7440, process exit 0, 4.627 s wall and 3.313 s process CPU. The [short-run manifest](../../../artifacts/geom001-g1-short/manifest.json) reports PID 22720, exit 0, 29.429 s wall and 18.672 s process CPU. Each ran with one Torch CPU thread. The separate geometry tests passed both registered cases. The REP GPU process continued independently.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 scripts/run_geometry.py --mode screen --config configs/experiments/geom001_g1.json --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --ledger C:/Users/Ryaan/Desktop/qrkd/artifacts/proto001-group-ledger-v1/vision/mnist.selected.json --train001 C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-fixed --bank C:/Users/Ryaan/Desktop/qrkd/artifacts/BANK-001-B1-MNIST-20261122 --output artifacts/geom001-g1-screen-replay
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 scripts/run_geometry.py --mode short --config configs/experiments/geom001_g1.json --vision-root C:/Users/Ryaan/Desktop/qrkd/data/vision --ledger C:/Users/Ryaan/Desktop/qrkd/artifacts/proto001-group-ledger-v1/vision/mnist.selected.json --train001 C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-fixed --screen artifacts/geom001-g1-screen-replay --output artifacts/geom001-g1-short-replay
```

The [evidence index](../../../research/evidence/GEOM-001-G1.json) records all file hashes. Reuse the exact BASE-002 fit-only teacher, ordered samples and tuple streams for P1, and lock the winner’s geometry and registered single-factor replacements before those runs. The language analogue and official confirmation are outside this partial evidence. No geometry jobs remain active.
