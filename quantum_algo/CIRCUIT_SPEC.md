# Frozen circuit and sampling specification

This file describes the implemented experiments. Current selected architecture: `AxisQuixer('y_x', seed)`, scaled-orthogonal W_E, local RY–RZ–RY Uff. It won the six-circuit comparison by mean validation cross-entropy. It has 3,742 real trainable scalars. Checkpoints `results/pqc_comparison/y_x_{42,43,44}.pt` store exact trained tensors; corresponding initial tensors are reproducible from code and seed. Prior initialization experiments also save explicit initial_states snapshots. This file specifies distributions, not a dump of every learned scalar.

## Input and state conventions

65 character IDs from sorted Tiny Shakespeare vocabulary; 16-character context predicts character 17. Embedding width 16. Three data qubits, Hilbert dimension 8, complex64 arithmetic. Qiskit little-endian basis |q2 q1 q0>. Every context starts from |000>=(1,0,0,0,0,0,0,0). No ancillas, hardware noise, finite shots, or physical postselection in training.

## Parameters and forward equations

| Parameter | Shape | Count | Definition |
|---|---|---:|---|
| E | 65×16 | 1040 | Learned character embeddings, initial iid N(0,1) |
| W_E | 12×16 | 192 | theta_j=W_E E[x_j], no bias, radians |
| a | 16 | 16 | Position magnitude logits |
| phi | 16 | 16 | Position phases in radians |
| c | 4 | 4 | Real cubic coefficients |
| alpha | 9 | 9 | Current local Euler Uff angles |
| W1,b1 | 32×9, 32 | 320 | First head layer |
| W2,b2 | 65×32, 65 | 2145 | Output head layer |

b_j=softmax(a)_j exp(i phi_j), with j=0 oldest and j=15 newest. M=sum_j b_j U(theta_j). P(M)=c0 I+c1 M+c2 M²+c3 M³, evaluated using Horner multiplication. v=P(M)|000>; fail if ||v||<1e-10. psi=Uff v/||v||. This is an ordinary matrix polynomial, not QSVT. M and P(M) generally are not unitary.

Features are [X0,Y0,Z0,X1,Y1,Z1,X2,Y2,Z2] expectations in psi. Logits=W2 ReLU(W1 f+b1)+b2. Softmax produces character probabilities. Gates use R_A(theta)=cos(theta/2)I-i sin(theta/2)A, A=X,Y,Z; controlled rotations activate on control=1.

## Character circuit Uj

The selected y_x layout, in chronological order: RY(theta0,q0), RY(theta1,q1), RY(theta2,q2), CRX(theta3,0→1), CRX(theta4,1→2), CRX(theta5,2→0), then repeat with theta6…theta11. Six local plus six controlled gates, full matrix 8×8. Same character shares its unitary across positions; position dependence is in b_j. All 65 unitaries are recomputed per training forward pass with gradients intact.

Tested axes: x_x, y_x, z_x, x_z, y_z, z_z. First letter replaces local RY; second replaces controlled RX. Two sweeps and twelve angles in every case. z_x and z_z cannot encode context in the normalized state starting from |000>. They are structural negative controls.

## Final circuit Uff variants

Current local_euler: for q=0,1,2 apply RY(alpha[3q]), RZ(alpha[3q+1]), RY(alpha[3q+2]). Nine angles, no entangling gates. Initial alpha iid N(0,0.1²) from a dedicated generator seed+10000. Uff is shared across contexts and independent of embeddings.

Earlier variants: identity (zero parameters); local_ry (3 angles); ring_1 (one RY/CRX sweep, 6); ring_2 (original two sweeps, 12); ring_4 (four sweeps, 24). Identity has no angles. Except ring_2, angles use generator seed+10000. ring_2 preserves the original constructor's twelve N(0,0.1²) draws. All variants match other parameter tensors within each seed by constructing the original model first and replacing only Uff angles. Total quantum count=3733+Uff angle count.

## Initialization sampling methods

Original W_E: iid Uniform(-1/sqrt(16),1/sqrt(16)) = Uniform(-0.25,0.25). Original a_j=0.1j; phi_j=0; c=(0.1,0.5,0.25,0.15). Head weights and biases use PyTorch Linear defaults: first layer Uniform(-1/3,1/3); second Uniform(-1/sqrt(32),1/sqrt(32)). The embedding and head are classical trainable components.

Changes tested separately, with other parameters identical within a seed:

- w_xavier: Xavier uniform W_E, gain=1, bound sqrt(6/28).
- w_orthogonal (current): torch.nn.init.orthogonal_ on 12×16 W_E, gain=sqrt(1/3); W_E W_E^T=I/3 initially. This matches the original expected row squared norm.
- b_random: a_j iid N(0,0.5²), phi_j iid Uniform(-pi,pi), followed by the same softmax/complex-phase parameterization.
- c_dirichlet: NumPy Dirichlet([1,5,2.5,1.5]); mean equals original c. Positive and sum-to-one only at initialization, unconstrained thereafter.

W and b sampling use dedicated torch generator seed+20000. Dirichlet uses NumPy default_rng(seed+30000). Main seeds: 42,43,44. Base model construction calls torch.manual_seed(seed). Changing W does not change the embedded data or head. Current selected configuration uses w_orthogonal with original b and c.

## Data and optimization

Canonical source: https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt

SHA-256: 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed. 1,115,394 characters. Split raw text before windows into 1,003,854 / 55,769 / 55,771 characters. Sample 10,000 / 2,000 / 5,000 train/validation/test windows without replacement using NumPy default_rng(1729); overlap allowed within splits only. Exact indices saved in window_indices.npz.

Loss=-mean log softmax(logits)[target]. PyTorch complex autograd differentiates the real loss through all parameters. AdamW lr=.003, weight decay=.01 for every parameter, betas=(.9,.999), epsilon=1e-8. Clip global gradient norm to 1; batch size 128 (last batch smaller), 20 epochs, seeded randperm order each epoch. Select minimum validation cross-entropy checkpoint. Two CPU threads, deterministic algorithms enabled. Evaluate test accuracy, cross-entropy, perplexity=exp(cross-entropy). All quantum test features independently checked through Qiskit Operator matrices. Reused test set means these are exploratory comparisons.

## Transformer baseline

65×16 embedding, learned 16×16 position table initialized N(0,.02²), one pre-norm causal TransformerEncoderLayer, width16, 2 heads, feed-forward width32, GELU, dropout0, LayerNorm epsilon1e-5, final LayerNorm and 16→65 linear head. 4,657 parameters. PyTorch defaults initialize remaining layers. Train on final-token loss with identical data, batch order, optimizer and epochs. It is a small character language model, not a pretrained LLM.

## Numerical reproducibility

Exact packages in requirements-lock.txt (PyTorch 2.15.0, Qiskit 2.6.2, NumPy 2.5.5). Scripts: models.py, uff_variants.py, initialization.py, compare_pqc.py, benchmark.py. Checkpoints include architecture tags, seed, context and state_dict. Generation: python generate.py results/pqc_comparison/y_x_42.pt.
