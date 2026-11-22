# Initialization sampling benchmark

Two Uff architectures × five initialization schemes × three seeds, plus three freshly trained Transformer runs. Each model is fully retrained. Only the named parameter group changes at initialization; embeddings, Uff angles, prediction head, data windows and batch order are matched within each seed. All parameters remain trainable.

| Uff / model | Initialization | Parameters | Test accuracy ± SD | Perplexity | Validation CE | Training seconds |
|---|---|---:|---:|---:|---:|---:|
| local_euler | original | 3742 | 30.27% ± 0.29 pp | 11.778 | 2.4190 | 8.55 |
| local_euler | w_xavier | 3742 | 31.16% ± 0.11 pp | 11.563 | 2.3848 | 8.60 |
| local_euler | w_orthogonal | 3742 | 31.37% ± 0.34 pp | 11.533 | 2.3890 | 8.74 |
| local_euler | b_random | 3742 | 30.73% ± 0.33 pp | 11.523 | 2.3966 | 8.51 |
| local_euler | c_dirichlet | 3742 | 31.04% ± 0.56 pp | 11.503 | 2.3992 | 8.75 |
| ring_2 | original | 3745 | 30.33% ± 0.81 pp | 11.545 | 2.3983 | 9.54 |
| ring_2 | w_xavier | 3745 | 31.07% ± 0.63 pp | 11.477 | 2.3948 | 9.52 |
| ring_2 | w_orthogonal | 3745 | 30.89% ± 0.41 pp | 11.489 | 2.3876 | 9.21 |
| ring_2 | b_random | 3745 | 31.13% ± 0.33 pp | 11.515 | 2.3943 | 9.42 |
| ring_2 | c_dirichlet | 3745 | 30.57% ± 0.55 pp | 11.653 | 2.4001 | 9.14 |
| transformer | standard | 4657 | 32.27% ± 0.91 pp | 10.998 | 2.2947 | 3.37 |

## Sampling definitions

- **original:** W entries Uniform(-0.25,0.25); a_j=0.1*j; phases=0; c=(0.1,0.5,0.25,0.15).
- **w_xavier:** Only W changes: Xavier uniform, bounds ±sqrt(6/(16+12)) ≈ ±0.46291, gain 1.
- **w_orthogonal:** Only W changes: orthogonal rows, gain sqrt(1/3), matching original expected row squared norm.
- **b_random:** Only b initialization changes: a_j iid Normal(0,0.5²), phases iid Uniform(-pi,pi); b=softmax(a)*exp(i*phase).
- **c_dirichlet:** Only c changes: Dirichlet(alpha=(1,5,2.5,1.5)), mean=(0.1,0.5,0.25,0.15).

The orthogonal initialization controls scale relative to the original distribution; Xavier has larger expected weight variance. The b experiment changes both magnitude and phase initialization, so their effects cannot be separated from this comparison. Dirichlet coefficients sum to one only at initialization; subsequent AdamW steps leave them unconstrained.

local_euler is local RY–RZ–RY (9 Uff angles); ring_2 is the original two RY/CRX sweeps (12 Uff angles). Character Uj circuits remain unchanged. Models have 3,742, 3,745, and 4,657 parameters for local_euler, ring_2, and Transformer respectively.

Protocol: 16-character context, 10,000 train / 2,000 validation / 5,000 test windows, fixed data seed 1729, initialization/training seeds 42/43/44, 20 epochs, AdamW lr=0.003, weight decay=0.01, batch=128, gradient norm clip=1, two CPU threads. Best epoch selected by validation cross-entropy. ± is sample standard deviation across seeds, not a confidence interval. Timings include validation and are implementation-dependent.

Initialization selected by mean validation cross-entropy, separately per architecture: {'local_euler': 'w_xavier', 'ring_2': 'w_orthogonal'}. All test rows are reported descriptively. This is a continuing exploratory benchmark on a reused test set, not an untouched final generalization test. No statistical significance claim is made.

Every quantum checkpoint is independently verified through Qiskit on all test windows. Raw errors and per-seed metrics are in metrics.json. Initial state_dict snapshots are in initial_states/; trained checkpoints are in this directory.
