# Character PQC comparison

Fixed local RY–RZ–RY Uff and scaled-orthogonal W_E. Each character circuit has two sweeps of three local rotations followed by controlled rotations on 0→1, 1→2, 2→0, for 12 angles. Same sampled data, three seeds, 20 epochs, validation-selected checkpoints. All quantum models have 3,742 parameters.

| Local / controlled axis | Test accuracy ± SD | Perplexity | Validation CE | Mean training seconds |
|---|---:|---:|---:|---:|
| x_x | 30.04% ± 0.39 pp | 11.902 | 2.4217 | 8.28 |
| y_x | 31.37% ± 0.34 pp | 11.533 | 2.3890 | 8.18 |
| z_x | 14.86% ± 0.00 pp | 28.759 | 3.3341 | 8.19 |
| x_z | 30.73% ± 0.59 pp | 11.557 | 2.3996 | 8.30 |
| y_z | 30.23% ± 0.58 pp | 11.720 | 2.4170 | 8.31 |
| z_z | 14.86% ± 0.00 pp | 28.759 | 3.3341 | 8.24 |
| transformer | 32.27% ± 0.91 pp | 10.998 | 2.2947 | 3.45 |

Best quantum architecture by mean validation cross-entropy: y_x.

x/y/z denote Pauli RX/RY/RZ and CRX/CRY/CRZ. y_x reproduces the previous character circuit. z_z is a deliberately diagonal control: acting on |000>, all diagonal matrices preserve its direction, so normalization and fixed Uff leave no context-dependent readout. This tests the importance of amplitude mixing.

These are exploratory results on the reused test set. ± is seed standard deviation, not a confidence interval. No significance or quantum advantage claim. Uff, embeddings, prediction head, position and polynomial initialization are matched within each seed. All parameters train jointly. Qiskit independently verifies every test example.

The z_x circuit is also context-independent for this starting state: local RZ preserves |000>, and every CRX control remains zero. Both z_x and z_z therefore learn an unconditional character predictor. Their low accuracy is structural, not evidence that RZ gates are generally unhelpful.
