# MidQwest: Quixer versus a basic quantum encoder

This package provides a differentiable PyTorch statevector simulation and a character-level Tiny Shakespeare benchmark. Its entry point is `python -m midqwest`. It is separate from the top-level `benchmark.py` experiment and its `results/` artifacts.

The supplied ChatGPT share returned a preview without the conversation text. This implementation therefore has **not been checked against that project outline**. “Basic encoder” is provisionally interpreted as sequential quantum angle encoding. A small classical Transformer is also included. These are small next-character models, not pretrained LLMs.

## Run from the project root

The local `.venv` is installed and tested. For a fresh installation:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

Download data and run the default three-seed comparison:

```sh
.venv/bin/python -m midqwest download
.venv/bin/python -m midqwest benchmark --out runs/new-comparison
```

Run directories must be new. Default settings are 4 qubits, 16-character context, width 32, one encoding layer, polynomial degree 3, batch size 32, 1,000 optimizer steps, seeds 0/1/2, and one CPU thread. Use `--models quixer basic` to exclude the classical model. All options appear under `benchmark --help`.

```sh
.venv/bin/python -m pytest -q tests
.venv/bin/python -m midqwest circuit --qubits 4 --context 16 --degree 3
.venv/bin/python -m midqwest generate runs/benchmark/quixer-seed0/best.pt --prompt 'ROMEO:' --length 200
```

Quick functional run:

```sh
.venv/bin/python -m midqwest benchmark --out runs/quick-check \
  --steps 5 --eval-every 5 --eval-windows 32 --batch-size 4 \
  --context 4 --qubits 2 --width 16 --seeds 0
```

CPU and CUDA are supported; MPS is excluded because the statevectors are complex. CUDA deterministic BLAS may require `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python. `requirements-tested.txt` at the project root records the tested Python 3.14/macOS ARM dependencies; use `pyproject.toml` for portable dependency ranges. No quantum hardware account is needed.

## Circuit definition and limits

Both quantum models use the same learned character embedding, embedding-to-angle projection, one-layer feedforward circuit, and X/Y/Z expectation readout with a classical prediction head. Shared parameters start identically for paired seeds. Each token circuit uses ansatz 14: RY gates, a directed ring of controlled RX gates, another RY bank, and a reverse ring of controlled RX gates. There are `4 * qubits * layers` token angles. Rotations use `exp(-i theta P/2)`; wire 0 is the least significant bit.

- `basic`: apply each context token's unitary sequentially to the same register in temporal order.
- `quixer`: use learned complex position weights to form `M = sum_j b_j U_j`, then evaluate `p(M)|0>` with a trainable real polynomial. LCU weights and polynomial coefficients are separately L1-normalized. Normalize the resulting state, apply the feedforward circuit, and measure.
- `transformer`: one causal attention layer, two heads, learned positions, and a final-position prediction head.

The Quixer path follows the effective polynomial-of-LCU algorithm in the authors' public simulator. **It does not implement gate-level QSVT phase synthesis.** For a general nonnormal matrix, `p(M)` is not a singular-value polynomial transform. No LCU ancilla circuit, finite shots, noise, amplitude amplification or hardware latency is simulated. The token gates themselves are simulated with differentiable complex statevectors.

The effective postselection probability is `||p(M)|0>||²`. A numerically zero probability raises an error. Mean inverse probability is recorded separately; it excludes shot costs and circuit synthesis overhead. Circuit inspection reports simulator token-gate applications, not compiled hardware resource counts. The two quantum models differ in circuit depth and inductive bias.

## Evaluation protocol

The corpus is split contiguously 80/10/10 before window construction. Windows never cross split boundaries. The tokenizer is fitted only on training characters, with a reserved unknown ID: 66 IDs for the downloaded corpus. Dataset SHA-256 and split boundaries are stored.

Models receive identical training windows for each seed and predict one next character per context. AdamW uses learning rate 0.003, weight decay 0.01, and gradient clipping at 1.0. The lowest validation-loss checkpoint is selected, including the initial untrained checkpoint; test data are evaluated after selection. By default, evaluation uses 1,024 evenly spaced eligible windows per held-out split. Use `--eval-windows 0` to score every eligible position. Final partial batches are weighted by target count.

The comparison matches the training-data budget, not wall-clock cost or exact parameter count. Complex parameters count as two real values. Reported metrics include cross-entropy, character perplexity, bits per character, accuracy, timing, throughput and postselection probability. Training time excludes evaluation, checkpoints, plotting and initialization. Character perplexity is not comparable to word-level paper results. These experiments do not establish quantum speedup.

## Completed benchmark, November 22, 2026

Three seeds, 1,000 steps per model and seed, 1,024 held-out test windows. Values are mean ± sample standard deviation; lower is better.

| Model | Real parameters | Test bits / character | Character perplexity |
| --- | ---: | ---: | ---: |
| Quixer-style polynomial mixer | 5,286 | 3.672 ± 0.054 | 12.75 ± 0.47 |
| Basic quantum encoder | 5,250 | 4.089 ± 0.050 | 17.03 ± 0.58 |
| Classical Transformer | 13,346 | 3.416 ± 0.008 | 10.67 ± 0.06 |

The Quixer-style model beat the sequential quantum encoder in this run; the larger Transformer scored best. Mean effective Quixer postselection success was 0.133. These are fixed-budget initial results, not a converged paper reproduction or a hyperparameter search.

See [plot](../runs/benchmark/benchmark.png), [raw metrics](../runs/benchmark/results.csv), [aggregate metrics](../runs/benchmark/summary.json), and [settings](../runs/benchmark/config.json). Each model/seed directory contains `best.pt`, `history.json`, and `result.json`. The run includes seed-0 generated text samples, corpus metadata, environment versions, and a source SHA-256 manifest.

All 17 package tests passed. Checks include independent dense-matrix equivalence, explicit gate actions, Pauli-Y signs, complex numerical gradients, squared-norm postselection, trainability, token order sensitivity, paired initialization, split isolation, training-only vocabulary, checkpoint generation, and output artifacts.

## Sources

- [Quixer paper](https://arxiv.org/abs/2406.04305).
- [Authors' simulator](https://github.com/Quantinuum/Quixer/blob/main/quixer/quixer_model.py), informing the algorithm and ansatz in this independent PyTorch implementation.
- [Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).
