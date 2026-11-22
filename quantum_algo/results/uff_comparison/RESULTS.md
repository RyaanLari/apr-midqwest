# Uff comparison

Each model trained independently for 20 epochs on the same 10,000 / 2,000 / 5,000 training / validation / test windows. Seeds 42, 43, 44. Non-Uff quantum parameters and batch order match at initialization within a seed. Checkpoints selected by validation cross-entropy. ± denotes sample standard deviation across seeds, not a confidence interval.

| Uff / model | Parameters | Test accuracy | Perplexity | Training seconds |
|---|---:|---:|---:|---:|
| identity | 3733 | 30.90% ± 0.77 pp | 11.459 | 7.36 |
| local_ry | 3736 | 30.23% ± 0.62 pp | 11.588 | 8.20 |
| local_euler | 3742 | 30.27% ± 0.29 pp | 11.778 | 8.97 |
| ring_1 | 3739 | 30.55% ± 0.23 pp | 11.506 | 8.54 |
| ring_2 | 3745 | 30.33% ± 0.81 pp | 11.545 | 8.70 |
| ring_4 | 3757 | 30.33% ± 0.81 pp | 11.751 | 10.04 |
| transformer | 4657 | 32.27% ± 0.91 pp | 10.998 | 3.59 |

Uff definitions (execution order):

- identity: fixed 8×8 identity; no angles.
- local_ry: RY on each qubit; 3 angles, no entanglement.
- local_euler: RY–RZ–RY on each qubit; 9 angles, no entanglement.
- ring_1: RY on qubits 0,1,2 then CRX 0→1,1→2,2→0; 6 angles.
- ring_2: original two such sweeps; 12 angles.
- ring_4: four such sweeps; 24 angles.

Character circuits Uj remain the original two-sweep ansatz in every model. All parameters are trained, except identity has no Uff parameters. This measures retrained architectures, not swapping Uff on a fixed trained representation. Local rotations can be absorbed into the first linear readout layer because all three local Pauli expectations are retained; their effects primarily concern optimization and regularization. Entangling circuits can expose correlations beyond those local expectations.

Timings are CPU wall time with two threads and include validation. They are implementation-dependent single-run measurements per seed. Parameter counts differ. No per-variant hyperparameter tuning was done. Test comparisons are descriptive, not evidence of statistical significance. Reusing this test set for further tuning would require a fresh held-out evaluation.

Full per-seed metrics, Qiskit verification errors, epoch histories and checkpoints accompany this report.
