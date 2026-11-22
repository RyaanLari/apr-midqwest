# Post-chain HS1 missed the predictive-rank gate

On the six retained fitting windows, mean Spearman correlation with the teacher's next-token distances was **−0.12381** for post-chain HS1 versus **+0.66667** for global row-L2 R1. HS1 without CNOTs produced the same rank vectors as global row-L2 on all six windows. Post-chain HS1 improved on only **1 of 6**. All six weighted raw student gradient norms were finite and positive. The joint gate therefore fails on the three rank comparisons, and the observable closes without a fresh gradient or learning run. [Frozen protocol](PROTOCOL.md) · [Values, adjoints and timing samples](result.json)

| Historical B4 | Global row-L2 R1 ρ | Post-chain HS1 ρ | No-CNOT HS1 ρ | Weighted post-chain raw student gradient L2 |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.77143 | 0.37143 | 0.77143 | 1.5214e−4 |
| 34 | 0.71429 | −0.77143 | 0.71429 | 4.5263e−4 |
| 52 | 0.82857 | −0.94286 | 0.82857 | 2.0529e−4 |
| 73 | 0.14286 | −0.31429 | 0.14286 | 4.6652e−4 |
| 94 | 0.71429 | 0.77143 | 0.71429 | 4.6104e−4 |
| 115 | 0.82857 | 0.14286 | 0.82857 | 3.5167e−4 |

These are six known fitting contexts and all six unique teacher edges per context. The readout changed the geometry even though the row-L2 encoder was constant. Post-chain teacher diagonal purity ranged from 0.62791 to 0.72141 and was left unnormalized. The advance decision used actual 1−K off diagonal. Agreement on this reused sample cannot establish quality or rule out other observables.

## Exact contraction and gradient

Let x denote the input computational-basis labels. The CNOT chain maps bit q to output parity x₀⊕…⊕x_q. Conjugating output Z_q therefore gives the prefix product Z₀⋯Z_q. Pulling back an output-bit flip X_q flips input q and q+1 for q below the last wire, and only the last wire at the end. An Ry product state has single-site X and Z expectations sin θ and cos θ. Multiplication across its independent sites yields

\[
X_q=\sin\theta_q\sin\theta_{q+1}\quad(q<3),\qquad
X_3=\sin\theta_3,\qquad
Z_q=\prod_{j=0}^{q}\cos\theta_j,\qquad Y_q=0.
\]

All amplitudes are real, so Y vanishes. For each wire, writing its density matrix as \((I+\mathbf b\cdot\boldsymbol\sigma)/2\) and using Pauli trace orthogonality gives \(\mathrm{Tr}(\rho_x\rho_y)=(1+\mathbf b_x\cdot\mathbf b_y)/2\). Averaging gives the registered HS1 score. Dropping CNOTs yields the simple score \((1+\mathrm{mean}_q\cos(\theta_{x,q}-\theta_{y,q}))/2\), which differs algebraically from global row-L2 R1 despite identical ranks on these examples. [Contracted and dense implementations](observable.py)

The Z prefix can be differentiated by reversing \(Z_q=Z_{q-1}\cos\theta_q\), with \(Z_{-1}=1\), using product-rule adjoints and no division by a cosine. The native path differentiates through each bin mean, L2 normalization and cyclic wire sum. The normalization Jacobian above epsilon is \((I-zz^\top)/\lVert b\rVert\) for \(z=b/\lVert b\rVert\). Below the clamp it is \(I/\epsilon\). At the radial equality kink the two one-sided derivatives were 1 and 0 in scaled units and PyTorch selected 0. Explicit zero and near-zero pooled rows matched dense derivatives after epsilon scaling and agreed with central differences on each smooth side.

On all six archived FP32 role pairs, the worst exact dense discrepancy was 2.39e−7 in score, 3.64e−11 in weighted Huber raw-hidden VJP and 5.59e−9 in signed raw-hidden score VJP. FP64 discrepancies were at most 5.56e−16, 7.88e−20 and 6.94e−18, respectively. Six independent dense finite differences on the first real window agreed to 4.67e−14. The repeated 01 score matched exactly in each role and combined its two signed cotangents. The teacher adjoint was absent and each real weighted student adjoint was checked across all 1,536 raw coordinates. Shape, keys and row hashes linked both roles to physical B1 zero. [Evidence and source pins](result.json)

## Matched classical cost

The table gives synchronized CPU wall medians and p10–p90 in milliseconds over 101 alternating repetitions after 30 warmups. Forward includes a live student graph, teacher without gradient, role-specific pooling and normalization, exact ordered scores and weighted Huber. Backward returns the gradient on the full raw student tensor. The two timed graphs use the same actual inputs and pairs, with no teacher cache. CPU3 used one Torch thread. Storage is unique non-input autograd-saved tensor storage measured by hooks, independent of overall process working set.

| Workload and backend | Forward ms | Backward ms | Forward / backward median ms per ordered pair | Saved storage |
| --- | ---: | ---: | ---: | ---: |
| First real window, closed | 3.358 [2.462, 4.332] | 2.441 [1.742, 2.918] | 0.840 / 0.610 | 1,088 B |
| First real window, dense | 5.974 [4.674, 9.976] | 4.846 [3.833, 6.737] | 1.494 / 1.212 | 2,480 B |
| Six real windows, closed | 3.421 [2.337, 5.389] | 2.398 [1.686, 4.289] | 0.143 / 0.100 | 6,528 B |
| Six real windows, dense | 6.244 [3.955, 13.960] | 4.950 [3.158, 8.059] | 0.260 / 0.206 | 14,240 B |

Each denominator is the ordered occurrences per role (4 or 24). Both role evaluations are included in the measured forward. The closed forward was 1.78× and 1.83× faster in these two median comparisons and backward was 1.99× and 2.06× faster. The process peak working set of 354,627,584 bytes covers the interpreter, correctness checks and both backends combined. It is separate from saved storage and gives no per-backend allocation maximum.

With \(V\) role endpoints, \(P\) ordered pairs, input width \(D\) and \(n\) wires, the closed calculation costs \(O(VD+(V+P)n)\) per role and stores \(2Vn\) post-chain XZ values, plus pooled and pair workspaces. The linear-time mathematical reverse pass follows the same recurrence. The measured implementation delegates the prefix VJP to PyTorch at \(n=4\). The compared dense implementation stores \(V2^n\) real amplitudes and traces \(n\) one-wire marginals in \(O(Vn2^n)\) work after pooling. Per pair both paths use \(O(n)\). These are costs of the same exact circuit kernel on CPU. No hardware timing or learning effect is measured.

Replay with the project interpreter and a fresh output file using python -s -B -X utf8 workstreams/classical_baselines/language_local_observable/run.py --cpu 3 --output <fresh-result.json>. The source freeze is 68b570e00a33cd067509e91dff5154af7ec61d9c. The retained result SHA-256 is f05f683a0a4d0b0022eaf5c80521805fbc0cdf958a1345e65356b75e528f2cb7. It used the exact selected rows at a69940bce95e3c8dee7cd549c56710431d875689 and signed JS distances at 7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4. No model weights, logits, new data, optimizer steps or development scores were opened or produced. [Execution source](run.py)
