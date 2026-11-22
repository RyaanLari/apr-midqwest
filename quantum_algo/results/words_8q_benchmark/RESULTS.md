# Eight-qubit quartic benchmark

Status: four_rounds_evaluated. Hard compute limit: 3,600 seconds. Data: 10,000 train / 2,000 validation / 5,000 test word windows; context3; vocabulary8192; embedding32. Seeds42,43,44; batch32; up to20 epochs; AdamW lr=.003 and weight decay=.01. One epoch per model/seed per round. Checkpoint selected by validation CE.

| Model | Epochs completed per seed | Parameters | Test accuracy ± SD | Known-word accuracy | Test perplexity |
|---|---|---:|---:|---:|---:|
| ry_crx | 42: 4, 43: 4, 44: 4 | 534595 | 12.56% ± 0.00 pp | 0.00% | 645.55 |
| ry_crz | 42: 4, 43: 4, 44: 4 | 534595 | 12.58% ± 0.02 pp | 0.03% | 636.09 |
| ry_mixed | 42: 4, 43: 4, 44: 4 | 534595 | 12.59% ± 0.06 pp | 0.18% | 640.95 |
| transformer | 42: 4, 43: 4, 44: 4 | 539104 | 12.83% ± 0.42 pp | 3.24% | 662.45 |

## Validation progress

| Model | Seed | Best epoch | Best validation CE | Validation accuracy at best epoch |
|---|---:|---:|---:|---:|
| transformer | 42 | 1 | 6.5140 | 12.30% |
| ry_crx | 42 | 1 | 6.5042 | 11.55% |
| ry_crz | 42 | 1 | 6.5016 | 11.55% |
| ry_mixed | 42 | 1 | 6.5063 | 11.55% |
| transformer | 43 | 1 | 6.5217 | 12.00% |
| ry_crx | 43 | 1 | 6.5165 | 11.55% |
| ry_crz | 43 | 1 | 6.4942 | 11.60% |
| ry_mixed | 43 | 1 | 6.5117 | 11.90% |
| transformer | 44 | 1 | 6.5654 | 12.15% |
| ry_crx | 44 | 1 | 6.5055 | 11.55% |
| ry_crz | 44 | 1 | 6.4787 | 11.55% |
| ry_mixed | 44 | 1 | 6.4955 | 11.55% |

Quantum models: eight data qubits; W_E40×32 with scaled orthogonal initialization; 40-angle Uj includes the final RY layer; local RY–RZ–RY Uff; real polynomial starts at (0.025,0.35,0.30,0.025,0.30) and trains freely. Transformer: width32, two attention heads, one causal block, feed-forward width32. Both predict only the next word from three preceding words.

This is a fixed-budget comparison without per-model hyperparameter tuning. ± is sample standard deviation across seeds, not a confidence interval. Unknown targets are included in overall accuracy/perplexity and excluded from known-word accuracy. All vocabulary fitting uses training data only. If interrupted by the time limit, partial validation results are not final test benchmarks; remaining test evaluation was not performed after the cutoff.

Best checkpoints, vocabulary, window indices and per-epoch metrics are preserved. Earlier architecture results are not directly comparable to this eight-qubit model.

## Interpretation and stopping

Training was stopped at the user's request after four complete rounds. All 12 runs selected epoch1 by validation loss. Some fifth-round work occurred before the stop; it is excluded from the comparison and preserved separately in progress_at_stop.json. No selected checkpoint came from epoch5. Full training and held-out evaluation ended approximately17.23 minutes after launch, below the one-hour cap.

The sampled test unknown-target rate is12.56%, so always predicting `<unk>` scores12.56%. Quantum top-1 results are close to that baseline and known-word accuracy is near zero. The Transformer predicts more known words but also performs poorly. RY+CRZ has lower mean perplexity; this is not evidence of a useful semantic or quantum advantage. The small training sample, large vocabulary and fixed shared learning rate warrant further validation-only tuning before drawing architectural conclusions.
