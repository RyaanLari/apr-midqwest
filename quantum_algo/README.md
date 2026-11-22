# Three-qubit matrix language-model benchmark

This implements the planned non-hardware Quixer-inspired model and a small causal Transformer on Tiny Shakespeare next-character prediction. A token is one character, not a word or a subword. This is a small language-model experiment, not a pretrained large language model.

## Run

Use Python 3.11 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_models
python benchmark.py --epochs 20 --seeds 42 43 44 --output results/benchmark
python generate.py results/benchmark/quixer_42.pt
python generate.py results/benchmark/transformer_42.pt
```

`requirements-lock.txt` records the exact environment used for the supplied run. The dataset is downloaded automatically if `data/input.txt` is absent. Each output directory contains metrics, per-epoch histories, selected model checkpoints, and the exact sampled window indices (relative to each split). Use a new output directory to preserve an old run.

## Quantum path

1. Embed each of 65 characters into 16 real values; a bias-free 16-to-12 projection supplies gate angles.
2. Build 8-by-8 unitaries on three qubits. The explicit gate layout is two sweeps, each applying RY to qubits 0, 1, 2 then CRX along 0→1, 1→2, 2→0. This is a concrete Quixer-inspired ansatz, not a claim of exact reproduction of the paper.
3. Mix the 16 positions: `M = sum_j softmax(a)[j] exp(i phi[j]) U[token[j]]`. Position parameters are learned and initially unequal.
4. Evaluate `P(M) = c0 I + c1 M + c2 M² + c3 M³` using Horner multiplication. Apply it to `|000>`, normalize, then apply a learned 12-angle final unitary.
5. Calculate X, Y, Z expectations on each qubit and pass the nine real features through a 9→32→65 ReLU head.

All 3,745 parameters are trained with PyTorch complex autograd. No shots, noise, hardware, position register, ancillas, or controlled SELECT circuits are simulated. Qiskit independently constructs all character and final circuit matrices at each selected checkpoint and evaluates every test window. Features and logits must agree within explicit tolerances.

The ordinary matrix polynomial is not generally equivalent to a QSVT singular-value transform for a complex non-Hermitian matrix. Normalization here does not model physical postselection cost or imply quantum speedup.

## Classical comparison and protocol

The baseline has one pre-normalized causal Transformer block, width 16, two attention heads, feed-forward width 32, learned position embeddings, GELU, and a final vocabulary projection. It is a standard autoregressive neural-network approach at deliberately small scale. Parameter counts are reported; they are not exactly matched.

The canonical text is split contiguously 90/5/5 **before** constructing windows. Split lengths are 1,003,854 / 55,769 / 55,771 characters (integer rounding). Training vocabulary matches the corpus's 65 characters. With data seed 1729, sample without replacement 10,000 training, 2,000 validation, and 5,000 test windows. Overlapping windows may occur inside a split, never across splits. The data SHA-256 is recorded.

Both models see the same examples and seeded batch order, 16-character context, and one next-character target per window. Both use AdamW, learning rate 0.003, weight decay 0.01, batch size 128, gradient clipping at 1, and 20 epochs. Select the lowest validation cross-entropy checkpoint independently for each model and seed, then evaluate test accuracy, cross-entropy, and character perplexity. There is no test-driven tuning. Three seeds vary model initialization and training order while keeping the data fixed.

Timings are CPU wall time. Training time includes validation and checkpoint selection in memory; excludes final test/Qiskit verification and disk checkpoint writing. Evaluation throughput includes the entire matrix-model forward pass, including vocabulary unitary construction. Qiskit verification time is separate. Peak RSS is the process-wide high-water mark, not isolated memory per model. Runtime comparisons are specific to this implementation and machine.

## Files and checks

- `models.py`: differentiable gates, matrix mixer, Transformer, independent Qiskit evaluation.
- `benchmark.py`: dataset sampling, training, model selection, metrics and checkpoints.
- `generate.py`: checkpoint-based text generation.
- `test_models.py`: full unitary/Qiskit agreement, unitarity, Pauli readout parity, gradient flow through every parameter group, and causal-mask isolation.
- `RESULTS.md`: measured results from the supplied run.

This is an initial fixed-budget benchmark. A stronger comparison would use more training data, validation-only learning-rate searches with equal budgets, and larger Transformer baselines. Sampled test windows overlap, so simple independent-sample confidence intervals would overstate precision.

## Sources

- Dataset: https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt
- Standard character-level Transformer example: https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py
- PyTorch Transformer layer: https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html

## Uff ablation comparison

Run `python compare_uff.py` to compare five trainable Uff architectures, a fixed identity, and the Transformer, with three seeds and the original training budget. Results are in `results/uff_comparison/RESULTS.md`. Run `python -m unittest -v test_models test_uff` for verification. Example generation: `python generate.py results/uff_comparison/identity_42.pt`.

`uff_variants.py` defines the variants and independent Qiskit circuits. The original benchmark remains available. For the comparison, all non-Uff quantum parameters start identically within a seed, and each model is fully retrained.

## Initialization sampling comparison

Run `python compare_initialization.py` to test one-factor changes to the embedding-to-angle matrix W_E, complex position coefficients b_j, and polynomial coefficients c_d. It compares local RY–RZ–RY and original two-sweep Uff models against a freshly trained Transformer, using 3 seeds and 20 epochs (33 runs). The output directory must be fresh; pass `--output` to select another directory.

See `results/initialization_comparison/RESULTS.md` for sampling definitions and measurements, and `initialization.py` for their implementation. `initial_states/` records the exact starting parameters for every run. Test with `python -m unittest -v test_initialization test_models test_uff`. Generate from a checkpoint, for example: `python generate.py results/initialization_comparison/local_euler__w_xavier_42.pt`.

## Character circuit gate comparison

Run `python compare_pqc.py` for six local/controlled rotation combinations with scaled-orthogonal W_E and local Euler Uff fixed. Results: `results/pqc_comparison/RESULTS.md`. Tests: `python -m unittest -v test_pqc`. Checkpoint generation supports these models, e.g. `python generate.py results/pqc_comparison/y_x_42.pt`.

## Circuit specification

`CIRCUIT_SPEC.md` records circuit parameters, all initialization schemes, sampling, training and data conventions.

## 8-qubit word model

See WORD_MODEL.md for the matrix-free 8-qubit, 8,192-entry, 32-dimensional word model, gate variants, vocabulary coverage and pilot limitations. Scripts: word_model.py, word_data.py, train_words.py, predict_words.py. Install requirements-words.txt. Existing character experiments are separate.
