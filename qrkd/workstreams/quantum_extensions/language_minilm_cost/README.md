# Cost and interpretation of the registered sparse causal control

22 November 2026 · W2-MINILM1 · Train-only census, before score exposure

The extra arm and its 127-update schedule were reserved before W2-LU1 outcomes. The primary-source interpretation was frozen at `a6a616f87c94f2db56dd4449f17268d5d847686d`. This cost check uses the objective fixed in `a90b8f25abc770bf8c0322465a8d6c5356c6e430` and coordinator registration `b68f32b3fe547e1a32739555ca4b81fe6b689660`. The ACL primary PDF returned 548,663 bytes, SHA-256 `3fb4923730442235aeb800990b393cab5e52ccfe48ddf7f0c55756eb16045c73`. [Primary-source equations and versioned Liu results](SOURCE.md) · [Exact input and registration hashes](result.json)

### Exact objective and access

Take the last GPT-2 block’s native fused Q/K/V projection after input layer normalization and before attention. Split Q, K and V first, then reshape each into 12 contiguous relation heads. The teacher uses 64 channels per relation head (width 768) and the student uses 32 (width 384). The teacher capture is detached and the student's projection stays live. Working relation arithmetic is FP32 with autocast disabled. This changes layer access relative to R1, whose input is the last output-layer-normalized hidden row, averaged into 32 contiguous bins and grouped onto four wires. The objectives share semantic token positions and training examples, but see different model activations. [Native R1 adapter](../language_complexity/CORRIGENDUM.md)

For each active query occurrence $q$, let $C(q)$ contain every eligible anchor in the **same first physical row** up to and including its predictor position. For projection $X$ in {Q, K, V} and relation head $a$, softmax the logits $X^j_{a,q}\cdot X^j_{a,k}/\sqrt{H_j/12}$ over $k\in C(q)$ in each role $j$. The raw auxiliary term is the **mean** of KL(teacher row || student row) over the three projection streams, 12 heads and ordered query occurrences. Wang et al. sum the three diagonal route losses. The registered mean divides their sum by three; the training-only norm calibration scales with that choice. Full bidirectional rows, all causal window keys, or all anchor queries would each produce a different conditional distribution or objective. Normalizing only the sampled keys defines a sparse conditional loss. [MiniLMv2 Eqs. 5–8](https://aclanthology.org/2021.findings-acl.188.pdf)

Four valid semantic anchors receive indices 0–3. R1 compares undirected scalar kernel values at (0,1), (1,2), (0,1), (2,3), retaining duplicate weight, then applies a mean Huber discrepancy. The control uses the later endpoints as ordered queries [1,2,1,3]. Their allowed anchor-key counts are 2,3,2,4. The first and third occurrences of query 1 have identical roles, keys and distributions. Compute that row once only if its multiplicity is restored. At three anchors the query order is [1,2,1] and its key counts are 2,3,2. A single selectable key would give identically zero categorical KL. Padding, future keys, positions outside the native ownership mask and other windows are excluded. Neither construction introduces trainable kernel parameters.

The unchanged base program uses task CE and temperature-2 output KD with equal weights, all four logical rows, and identical teacher, student initialization, token tape and optimizer. The MiniLM and R1 auxiliary terms use the first row. The MiniLM coefficient is set once on the first four structurally eligible training batches at seed 209837. Divide the root-sum-square of the four all-unique-student-parameter gradient norms of $4L_{R1}$ by the corresponding root-sum-square for raw MiniLM. The protocol handles zero or nonfinite norms as calibration failure. This matches a fit-only gradient norm budget at initialization. It does not equate gradient directions, later optimization trajectories or information access.

### Tape census and scaling

The training file and tokenizer reconstructed the signed schedule `c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513`. The program used 508 physical windows of 128 tokens, 65,024 transformer input-position visits and 32,976 owned prediction targets. There were 126 four-anchor updates and one three-anchor update. Counts below describe relation support before counting streams and heads. [Executable census and original paper-table parser](check.py) · [Exact counts](result.json)

| Quantity | Four-anchor update | 127-update tape |
|---|---:|---:|
| R1 ordered edges / distinct edges within updates | 4 / 3 | 507 / 380 |
| MiniLM ordered query rows / distinct query rows within updates | 4 / 3 | 507 / 380 |
| MiniLM allowed query–key cells / cells reusing repeated rows | 11 / 9 | 1,393 / 1,139 |
| Full causal first-window cells | 8,256 | 1,048,512 |
| Full causal all four windows | 33,024 | 4,194,048 |
| Full bidirectional first-window cells | 16,384 | 2,080,768 |

With $r$ common heads, $U$ active anchors and $E$ allowed query/key cells, three diagonal streams require $3rE$ conceptual logits per role and $3E(H_T+H_S)$ forward dot-product multiply-accumulates across the roles. One ordinary update therefore contributes 396 logits per role and 38,016 dot-product multiply-accumulates. Across the actual tape the corresponding totals are 50,148 per-role logits and 4,814,208 multiply-accumulates. Reusing a repeated row reduces the latter to 3,936,384 with its original loss multiplicity. These are counts for direct dot products on allowed support; a dense masked implementation may execute additional work. Softmax, KL, casts, gathers, mask construction and student backpropagation are additional. Storing explicitly sampled logits and tapped rows costs $O(3rE+3U(H_T+H_S))$ scalar slots up to constant buffers. Holding the entire fused output in a hook can keep $3T H_j$ entries live for a role even when $U$ is four.

For length $T$, a dense causal prefix has $T(T+1)/2$ allowed cells and a square matrix has $T^2$ allocated cells per stream/head if materialized. A selected query scored over all causal contextual keys uses the sum of its prefix lengths, which can reach $O(UT)$ per window. The registered support uses only the eligible anchor keys. QRKD R1 instead reads one $H_j$-wide vector per anchor per role, constructs $B=32$ bin means then $n=4$ wire angles, and computes a scalar product of $n$ cosine-squared factors per distinct edge. Grouped R1 value and student VJP cost $O(U(H_T+H_S)+mn+p)$ for $p$ occurrences and $m$ distinct edges with $n\mid B\mid H_j$. The written two-block global fidelity also admits a four-state transfer with $O(n)$ work per edge. Greater circuit depth $d$ requires its own contraction bound. The local QRKD comparator is R1. [Corrected circuit resource derivation](../language_complexity/README.md)

The native causal transformer already computes the Q/K/V projections. Ordinary attention scores QK; it does not supply the three QQ/KK/VV relation distributions. The extra row KL and live backward, the R1 term, and the common full-vocabulary KD/head all have distinct costs. These counts do not establish a faster optimizer step or a learning difference. Charge the four-batch calibration, measured fit/evaluation wall and peak memory separately, and identify the existing joint W2-LU1 comparator costs when reporting the additional arm. The one-seed development comparison uses the registered 28-article, 118,080-target cohort. The source and census work opened no validation payload or utility result.

Replay from the worktree with the existing project Python and tokenizers dependency. The command emits aggregate cost counts and printed paper contrasts.

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
& $py -s -B -X utf8 workstreams/quantum_extensions/language_minilm_cost/check.py --canonical C:/Users/Ryaan/Desktop/qrkd
```
