# Compact vision classifiers for TRAIN-001

On 2026-11-22 UTC, all four classifiers passed the frozen CPU checks on official training rows 0–7. Under seed 20261122, each MNIST classifier reproduced the pinned third-party logits to the last bit on those eight images. The CIFAR-10 model is a local five-convolution reconstruction. Both sources report parameter counts, and the original appendix gives intermediate grid shapes. The published information leaves the original student and teacher layer definitions, initializations and teacher checkpoints unresolved. [Protocol and source links](PROTOCOL.md) · [Measurements](evidence.json)

| Dataset, role | Trainable parameters | Native tap per image | Smallest parameter-tensor gradient norm under classification CE |
| --- | ---: | --- | ---: |
| MNIST teacher | 6,690 | 12×4×4 | 0.0199404 |
| MNIST student | 1,725 | 12×4×4 | 0.126356 |
| CIFAR-10 teacher | 277,610 | 32×8×8 | 0.313601 |
| CIFAR-10 student | 79,946 | 32×8×8 | 0.276703 |

All trainable parameter tensors received finite, nonzero classification gradients. The tap-only derivative reached every convolutional weight tensor and stopped before both fully connected layers. For each dataset, eight images formed four groups of two. Using the accepted image adapter, row and group reversal preserved every selected student endpoint bitwise in both group and spatial modes. Teacher endpoints were detached. The first convolution received nonzero student derivatives under all four pairing checks. The test fixture uses group size two to bound computation on the eight-image sample. The paper describes groups of sixteen images in a batch of 64. This run measured shapes and derivatives only.

The CIFAR convolution parameter counts are 108, 864, 5,184, 6,912 and 9,216. The trunk has 22,284 parameters in both roles. The two-layer head adds (2048+1)h + 10h +10, where h is 124 or 28. Every parameter lies on the forward classification path. The pinned third-party CIFAR classifier has a 12×4×4 activation and only 6,708/2,067 trainable parameters, verified by instantiating it separately. S01 and S02 describe intermediate grids without specifying separate teacher/student layer names. The local models choose the same native grid for both roles. Their feature coordinates have the same pooling geometry and sample keys. Learned channels have independently initialized weights.

## Reproduction and integration

Use `build_vision_model("mnist", "student")` or the corresponding CIFAR-10/teacher arguments documented in the module. `model(images)` returns the logits. `model.forward_features(images)` returns logits and the live native NCHW tensor. Record the model's `architecture_id`, `feature_layer`, `feature_shape` and `grid_id` with the initialization seed and checkpoint digest. Supply floating preprocessed NCHW pixels appropriate to the model's `input_shape`. Teacher training, checkpoint selection and normalization choice belong to the consuming training protocol. [Vision models](../../../src/qrkd/vision_models.py)

Model commit `e61f30447b44322982c60cf5fe53ce0e308e1a36`. Runner and protocol commit `bc2ec17b4ffebf22a1b482fde7195eaa25796cf6`, clean tracked status. Local module Git blob contents have SHA-256 `523368730b9240cb743b988b91b2a6104a1fb63fdb7da305f34bf3ee17a4734a`. Torch 2.7.1+cu118 ran on CPU with one thread, NumPy 1.26.4. Unit discovery passed both tests. The raw metrics at `artifacts/train001-vision-models-20261122/metrics.json` have 13,010 bytes and SHA-256 `d54f976c486311abe75cde72e71b494c07426f06f289e8b36b16b6908d6b2ed7`. The tracked evidence JSON contains the same bytes in Git, including the per-parameter initialized tensor digests, logits/activation digests, four model counts, source file digests and selected train-file digests. Replaying in another checkout updates the run commit, provenance paths and status fields.

From the repository root, use the project environment and a fresh output filename. The check verifies the source and dataset bytes against pinned SHA-256 values before loading them. No official test file is opened by the checker.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 workstreams/reproduction/vision_models/check.py --data C:\Users\Ryaan\Desktop\qrkd\data\vision --upstream C:\Users\Ryaan\Desktop\qrkd\artifacts\src001-merlin-crosscheck-20261121-01\merlin --output artifacts/vision-model-replay.json
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_vision_models.py' -v
```

The controlled REP-001 training packet can now freeze its teacher recipe, data transforms, initialization and model IDs. These checks supply no training effectiveness or accuracy estimate.
