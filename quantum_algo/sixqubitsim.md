# Six-qubit Quixer simulation

This benchmark compares a six-qubit RY–CRX Quixer with a one-block causal Transformer on WikiText-2. Both models receive **two consecutive word tokens in their original order** and predict the word immediately after them. For example, one training window was `viking age` → `art`.

## Quixer word circuit

The CPU simulator holds a vector of 64 complex64 amplitudes for six data qubits. The basis is ordered as $\lvert q_5 q_4 q_3 q_2 q_1 q_0\rangle$, where $q_0$ is the least significant bit. Each prediction starts from $\lvert 000000\rangle$. The simulation uses zero ancillas and computes exact Pauli expectation values from the state vector.

A word ID selects an embedding $e_w\in\mathbb R^{32}$ from an $8192\times32$ table. A learned, bias-free projection produces the 24 gate angles in radians:

$$
\theta(w)=W_E e_w,\qquad W_E\in\mathbb R^{24\times32}.
$$

The embedding table starts with standard-normal entries. The projection starts with scaled orthogonal rows, so $W_E W_E^\top=I_{24}/3$. Each word uses the same embedding and circuit at either input position.

| Sweep | RY angles on qubits 0 through 5 | CRX angles on the ring edges |
|---|---|---|
| 0 | $\theta_0$ through $\theta_5$ | $\theta_6$ through $\theta_{11}$ |
| 1 | $\theta_{12}$ through $\theta_{17}$ | $\theta_{18}$ through $\theta_{23}$ |

Each sweep applies the RY layer first, then the controlled RX gates in the order $0\to1$, $1\to2$, $2\to3$, $3\to4$, $4\to5$, $5\to0$. The second CRX layer completes the word circuit.

### Unitary matrix representation

For rotation angle $t$, the single-qubit gate matrices are

$$
\begin{aligned}
R_X(t)&=\begin{pmatrix}\cos(t/2)&-i\sin(t/2)\\-i\sin(t/2)&\cos(t/2)\end{pmatrix},\\
R_Y(t)&=\begin{pmatrix}\cos(t/2)&-\sin(t/2)\\\sin(t/2)&\cos(t/2)\end{pmatrix},\\
R_Z(t)&=\begin{pmatrix}e^{-it/2}&0\\0&e^{it/2}\end{pmatrix}.
\end{aligned}
$$

Write $A^{(q)}=I_2^{\otimes(5-q)}\otimes A\otimes I_2^{\otimes q}$ for a $2\times2$ matrix acting on qubit $q$ in this basis. With $P_0=\lvert0\rangle\langle0\rvert$ and $P_1=\lvert1\rangle\langle1\rvert$, the controlled rotation on distinct qubits $q$ and $r$ is

$$
\operatorname{CRX}_{q\to r}(t)=P_0^{(q)}+P_1^{(q)}R_X^{(r)}(t).
$$

For each sweep $s\in\{0,1\}$, define its two layers by

$$
\begin{aligned}
Y_s &= \bigotimes_{q=5}^{0} R_Y(\theta_{12s+q}),\\
C_{s,q} &= \operatorname{CRX}_{q\to((q+1)\bmod 6)}(\theta_{12s+6+q}),\\
C_s &= C_{s,5} C_{s,4} C_{s,3} C_{s,2} C_{s,1} C_{s,0}.
\end{aligned}
$$

The resulting word operator is the **$64\times64$ unitary** $U(w)=C_1 Y_1 C_0 Y_0$, with the rightmost matrix acting first. The benchmark applies the gates directly to the amplitudes, which implements the same matrix action. The $24\times32$ projection supplies the angles for this unitary.

### Mixing the two word positions

For the ordered pair $(w_0,w_1)$, with $w_0$ the older word, the two learned magnitude logits $a_j$ and two phase angles $\phi_j$ define complex weights $b_j$. The model forms the weighted operator $M$ and applies a degree-four polynomial:

$$
\begin{aligned}
b_j &= \operatorname{softmax}(a)_j e^{i\phi_j},\\
M &= b_0U(w_0)+b_1U(w_1),\\
P(M) &= c_0 I_{64}+c_1 M+c_2 M^2+c_3 M^3+c_4 M^4.
\end{aligned}
$$

The magnitude logits start at $(0,0.1)$ and the phases start at zero. The real coefficients $(c_0,c_1,c_2,c_3,c_4)$ start at $(0.025,0.35,0.30,0.025,0.30)$ and train freely. The simulator starts with $t_0=\lvert000000\rangle$, computes $t_k=Mt_{k-1}$ by applying the two word circuits and summing their weighted outputs, and forms $v=\sum_{k=0}^4 c_k t_k$. This weighted polynomial can change the norm, so the simulator normalizes $v$ before the final circuit.

## Final unitary `Uff` and readout

On each qubit $q$, `Uff` applies $R_Y(\alpha_{3q})$, $R_Z(\alpha_{3q+1})$, and $R_Y(\alpha_{3q+2})$ in that order. These are local rotations. The full **$64\times64$ unitary** and the final state are

$$
U_{\mathrm{ff}}=
\bigotimes_{q=5}^{0}
\left[R_Y(\alpha_{3q+2})R_Z(\alpha_{3q+1})R_Y(\alpha_{3q})\right],
\qquad
\lvert\psi\rangle=U_{\mathrm{ff}}\frac{v}{\lVert v\rVert_2}.
$$

The 18 angles are learned, shared across all input pairs, and initialized with mean 0 and standard deviation 0.1 radians using a dedicated generator seeded with 10042. At the selected epoch-1 checkpoint, they were approximately:

| Qubit | First RY (rad) | RZ (rad) | Final RY (rad) |
|---:|---:|---:|---:|
| 0 | 0.148563 | −0.232586 | −0.081652 |
| 1 | −0.051271 | 0.103599 | −0.135510 |
| 2 | −0.146934 | 0.257807 | 0.033596 |
| 3 | −0.117944 | −0.016704 | 0.170508 |
| 4 | −0.065792 | −0.043280 | −0.243355 |
| 5 | −0.014459 | 0.071521 | −0.134227 |

For each qubit, the simulator computes $\langle\psi\rvert X^{(q)}\lvert\psi\rangle$, $\langle\psi\rvert Y^{(q)}\lvert\psi\rangle$, and $\langle\psi\rvert Z^{(q)}\lvert\psi\rangle$ in that order. The resulting 18 real features go through a biased $18\to32\to8192$ prediction head with ReLU between the two linear layers. Softmax gives a probability for each possible next word.

## Transformer baseline and parameter counts

The baseline has a learned 32-dimensional word embedding, a $2\times32$ learned positional embedding, and one pre-normalized causal Transformer block. It uses two attention heads, a feed-forward width of 32, GELU activation, and zero dropout. The block output at the second position passes through a final LayerNorm and a biased $32\to8192$ projection.

| Trainable tensor or group | Quixer shape and count | Transformer shape and count |
|---|---|---|
| Word embeddings | $8192\times32$ · 262,144 | $8192\times32$ · 262,144 |
| Angle projection | $24\times32$ · 768 | — |
| Position parameters | Two logits and two phases · 4 | $2\times32$ · 64 |
| Polynomial coefficients | $5$ · 5 | — |
| `Uff` angles | $6\times3$ · 18 | — |
| Attention | — | Q/K/V $96\times32$ with 96 biases, output $32\times32$ with 32 biases · 4,224 |
| Feed-forward layers | — | Two $32\times32$ weight matrices and two 32-element biases · 2,112 |
| LayerNorms | — | Three layers, each with a 32-element scale and bias · 192 |
| Hidden prediction layer | $32\times18$ with 32 biases · 608 | — |
| Vocabulary projection | $8192\times32$ with 8,192 biases · 270,336 | $8192\times32$ with 8,192 biases · 270,336 |
| **Total** | **533,883** | **539,072** |

## Data and training

- **Dataset.** WikiText-2 raw train, validation, and test splits. Tokenization lowercases words and retains internal apostrophes. Punctuation and numbers are discarded. The 8,191 most frequent training words plus `<unk>` form the vocabulary.
- **Sampling.** NumPy seed 1729 selects 10,000 training, 2,000 validation, and 5,000 test windows without replacement. Each window is a contiguous three-word span within one article. Training shuffles whole windows and preserves the order of tokens inside them. Both models used the same windows and batch order.
- **Optimization.** Seed 42, 21 epochs, batch size 32, AdamW with learning rate 0.012, weight decay 0.01, betas $(0.9,0.999)$, and epsilon $10^{-8}$. The global gradient norm was clipped to 1.0. Each example contributed one next-word cross-entropy term.
- **Checkpoint selection.** Each model's lowest-validation-loss checkpoint was retained and evaluated on the held-out test set. Both were from epoch 1. Epoch-21 validation metrics describe the models at the end of training.

## Results

Validation loss averages the negative natural log of the target probability across the 2,000 held-out validation targets, including `<unk>`. It is measured in **nats per token**. Its exponential is **unitless perplexity**. Accuracy is the fraction of targets that match the top prediction.

$$
L_{\mathrm{val}}=-\frac{1}{2000}\sum_{i=1}^{2000}\ln p(y_i\mid w_{i,0},w_{i,1}),
\qquad \mathrm{PPL}_{\mathrm{val}}=e^{L_{\mathrm{val}}}.
$$

| Model | Epoch | Validation accuracy | Validation loss (nats/token) | Validation perplexity |
|---|---:|---:|---:|---:|
| Quixer | 1 (best) | 12.25% | 6.446678 | 630.60 |
| Transformer | 1 (best) | 12.75% | 6.453585 | 634.97 |
| Quixer | 21 (final) | 14.10% | 8.476980 | 4,802.92 |
| Transformer | 21 (final) | 8.65% | 11.307057 | 81,394.05 |

![Validation next-word accuracy by epoch. Quixer finishes at 14.10% and the Transformer at 8.65%.](results/wikitext2_six_qubits/validation_accuracy_by_epoch.png)

At the selected epoch-1 checkpoints, held-out test accuracy was 12.72% for Quixer and 13.66% for the Transformer. The validation `<unk>` rate was 12.15%, which is also the accuracy of always predicting `<unk>` on this sample.

## Reproducing the run

With PyTorch, NumPy, PyArrow, and Numba available and the three dataset Parquet files in `data/wikitext2`, run from the repository root:

```sh
python results/wikitext2_32_angles/run.py --qubits 6 --context 2 --epochs 21 --lr 0.012 --output results/wikitext2_six_qubits_rerun
```

The runner checks the fused simulator against the PyTorch reference for logits and parameter gradients before training. The selected checkpoint files contain the exact trained tensors. [Benchmark runner](results/wikitext2_32_angles/run.py) · [Reference model](word_model.py) · [Transformer implementation](models.py#L94) · [Dataset source](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1)

[Per-epoch metrics](results/wikitext2_six_qubits/metrics.json) · [Data and vocabulary](results/wikitext2_six_qubits/data.json) · [Sampled window indices](results/wikitext2_six_qubits/window_indices.npz) · [Quixer checkpoint](results/wikitext2_six_qubits/ry_crx_42.pt) · [Transformer checkpoint](results/wikitext2_six_qubits/transformer_42.pt)
