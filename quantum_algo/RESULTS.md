# Measured benchmark results

Three initialization/training seeds (42, 43, 44), 20 epochs each; identical sampled data. Accuracy is next-character top-1 accuracy. ± is sample standard deviation across seeds, not a confidence interval.

| Model | Parameters | Test accuracy | Character perplexity | Mean training time |
|---|---:|---:|---:|---:|
| quixer | 3,745 | 30.33% ± 0.81 pp | 11.55 ± 0.11 | 8.86 s |
| transformer | 4,657 | 32.27% ± 0.91 pp | 11.00 ± 0.19 | 3.48 s |

Training-label majority baseline: 14.86% test accuracy.

| Model | Seed | Selected epoch | Test accuracy | Test cross-entropy | Test perplexity |
|---|---:|---:|---:|---:|---:|
| quixer | 42 | 20 | 30.96% | 2.4351 | 11.4172 |
| transformer | 42 | 18 | 31.28% | 2.4169 | 11.2111 |
| quixer | 43 | 20 | 29.42% | 2.4510 | 11.5995 |
| transformer | 43 | 20 | 32.48% | 2.3912 | 10.9267 |
| quixer | 44 | 18 | 30.60% | 2.4526 | 11.6185 |
| transformer | 44 | 16 | 33.06% | 2.3846 | 10.8550 |

Qiskit independently evaluated all 5,000 test windows for each quantum checkpoint. Maximum feature difference: 6.88e-07; maximum logit difference: 1.34e-05. Test predictions agreed in accuracy for every seed.

Process-wide peak RSS: 642.1 MiB. Environment: {'python': '3.14.2', 'torch': '2.15.0', 'platform': 'macOS-14.8.3-arm64-arm-64bit-Mach-O'}. Two CPU threads. Timings are single measured runs, not stabilized microbenchmarks.

The Transformer performed better in all three seeds. This initial experiment does not demonstrate a quantum accuracy or runtime advantage. It establishes a working differentiable three-qubit matrix pipeline and an independently verified Qiskit inference path. The models differ in parameter count and have not received separate hyperparameter searches.

Dataset SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. Full settings, epoch histories, and raw metrics are in `results/benchmark/metrics.json`.
