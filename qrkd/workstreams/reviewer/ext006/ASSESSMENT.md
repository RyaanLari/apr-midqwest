# Independent target-reuse review

The frozen four-wire S02 teacher cache served nine full CNN fits across three original-view architectures with 9,216 pair requests. A new cache served three fits on disjoint, translated images with 3,072 requests. All twelve cached/online pairs had identical saved parameter tensors. Across 52 checkpoints we rebuilt all 104 held-out prediction vectors, each using 384 images. Source-aware target reuse is supported for this teacher, these views and these architectures.

## Pixels, identities and derivatives

We independently reconstructed the label-blind ranking of 60,000 MNIST training images, removed 1,728 previously used IDs and recovered all 1,280 selected IDs in order. We checked each original/translated pixel array, original and view digest, label, and group uniqueness. Fresh execution of the fixed teacher on all images exactly reproduced the teacher logits and adapted features. An independent 16-amplitude calculation and a direct RBF formula reconstructed all 1,024 stored teacher-pair values to within 1.34e−15. These encompass two kernels, two views and 256 unique unordered pairs per cache.

We exercised 19 invalid requests including mismatched context fields, an incorrect digest, missing pair, wrong view, and semantic row misalignment. Reversing and repeating valid requests preserved their intended values. Scaling the last teacher convolution by 1.25 changed targets by RMS 0.001091. Translating the same images changed them by 0.000458. Incorrectly borrowing original-domain targets by ordinal position for newly selected translated images produced RMS 0.002703. The deliberate stale control can bypass validation by fetching valid original keys and then assigning their outputs to unrelated downstream images. Correct provenance must accompany the target into the training schedule.

We trained the narrow original-view student and the shallow shifted-view student independently through all 32 updates. Every parameter tensor changed, and both final parameter dictionaries matched the stored checkpoints exactly. At an independent initialization, a directional finite difference of the live relation loss on the first convolution gave 7.69718933e−7 against an autograd magnitude of 7.69718929e−7. Across the three shifted-view seeds, regenerated, stale, classical, KD-only and online arms all gave the same correct counts (77, 64, 63 of 384). This small outcome cannot establish a task-quality advantage from reuse.

## Cost

| Domain | Cold cache | Median target service per fit, cache / online | Actual paired fits | Inclusive lifecycle, cache / online |
| --- | ---: | ---: | ---: | ---: |
| Original | 43.315 ms | 9.476 / 131.116 ms | 9 | 14.226 / 16.189 s |
| Shifted | 60.526 ms | 11.207 / 133.715 ms | 3 | 6.063 / 6.000 s |

We recalculated the four 1/3/9/30-fit target-service forecasts from individual step measurements and the cold context, construction, serialization and verified reload. Both domains recover their target-service construction cost within one 32-update fit. The full observed shifted lifecycle took slightly longer with caching. Complete lifecycle includes source and teacher setup, fit and both evaluation captures, I/O, optimizer and model initialization, student fitting and both evaluations, and checkpoint writes. The original teacher was shared; its separate isolated pretraining time is unknown. These local wall-clock values refer to one host and the specified development cohort.

## Replay

From the reviewer worktree, run this CPU-only command. It verifies 118 manifest entries and reads only public training images and their derived study artifacts.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/reviewer/ext006/verify.py C:/Users/Ryaan/Desktop/qrkd C:/Users/Ryaan/Desktop/qrkd/artifacts/EXT-006-R1-20261122
```

The experiment used one 24-update MNIST teacher, three seeds per tested architecture, 32 updates per fit, and translated images from the same corpus. Cross-corpus or new-teacher transfer, protected performance and hardware costs remain unmeasured. [Independent measurements](results.json)
