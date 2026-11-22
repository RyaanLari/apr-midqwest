# Independent ALT-LM-01 review

**The projected Gaussian reproduced the local R1 training signal on all three retained state/window cases.** The largest pair-score gap was 0.00022448. The largest relative difference in the complete weighted raw student gradient was 1.313%. The cases cover two WikiText-2 training windows, one student initialization and two saved ordinary-KD endpoints. This evidence supports the producer's fit-local interpretation. Generalization to other windows, optimizer trajectories, development NLL and perplexity remains open. [Fit replay](numeric.json)

| Training state and seed | Largest student / teacher score gap | Relative raw gradient difference | Gradient cosine | Absolute gradient difference / certified upper bound |
| --- | ---: | ---: | ---: | ---: |
| Initialization, 104729 | 0.00003777 / 0.00020777 | 1.313% | 0.999998563 | 8.57e−8 / 1.13e−7 |
| Ordinary KD step 127, 104729 | 0.00000107 / 0.00020777 | 0.562% | 0.999999798 | 2.57e−8 / 2.89e−8 |
| Ordinary KD step 127, 104759 | 0.00013281 / 0.00022448 | 1.029% | 0.999991458 | 8.27e−8 / 2.16e−7 |

## Input geometry and verification

For a raw hidden width h, each of the 32 contiguous bins has width b=h/32. Coordinate i contributes to wire q=floor(i/b) mod 4 with weight 1/(b√32). The student and teacher have b=12 and b=24, respectively. Each role uses its own four token rows. The native ordered pairs (0,1), (1,2), (0,1), (2,3) repeat the first edge. Each receives one quarter of the mean Huber term. The frozen λ=0.025 here belongs to this fit replay.

With d the four signed wire differences, R=∏cos²(dq/2) and G=exp(−Σdq²/4). I rebuilt the raw-to-wire projection as a sparse pattern in a dense linear map, and independently evaluated R by multiplying the squared inner products of four individual Ry state pairs. Complex perturbations of every raw coordinate gave the signed score VJPs for all 1,536 student and 3,072 teacher coordinates per case. For the training gradient I held the teacher values fixed and perturbed each of the 1,536 student coordinates through the complete weighted Huber loss. All signed VJP norm differences, directions, and role scores agreed with producer records at the tolerances in the verifier. The masked selections were supplied as retained rows. This review verified the original seven file digests, per-role feature bytes, four offsets, training document IDs and edge order. An independent aggregation of the 76 producer parameter-tensor receipts reproduced a 0.5547% gradient difference and cosine 0.999999853 for one endpoint. The underlying transformer backward for that comparison is the producer's measurement. [Verifier](review.py) · [Accession and results](numeric.json)

## Finite-angle certificate

Write D(t)=−log cos²(t/2)−t²/4. We have D(0)=D′(0)=0 and D″(t)=tan²(t/2)/2. On |t|≤ρ<π, the derivative of tan gives |t|/2≤|tan(t/2)|≤|t|sec²(ρ/2)/2. With c=sec⁴(ρ/2), two integrations yield t⁴/96≤D(t)≤ct⁴/96. Thus Q=Σdq⁴/96 gives

```text
G(1 − exp(−Q)) ≤ G − R ≤ G(1 − exp(−cQ)) = U.
```

The individual wire derivatives are −Gdq/2 and −R tan(dq/2). Across cosine zeros the product derivative can instead be evaluated as −sin(dq)∏(k≠q)cos²(dk/2)/2. Integrating D″ once gives |tan(dq/2)−dq/2|≤c|dq|³/24. Therefore |∂q(G−R)|≤Rc|dq|³/24+|dq|U/2=Vq. This proves an absolute bound through the native training loss. The teacher and student score gaps are nonnegative, so the change in their signed residual is at most max(Ustudent,Uteacher). Each edge contributes at most

```text
(λ/4) [ max(Ustudent,Uteacher) |∂q Gstudent| + |Rstudent−Rteacher| Vstudent,q ]
```

to the absolute pooled gradient error at either endpoint. The bound uses the quadratic branch of delta-one Huber because the scores lie in [0,1]. Summing incident occurrences and pulling back by 1/(12√32) bounds every raw student coordinate. The table gives the resulting L2 bounds with ρ=0.5. A relative certificate would also need a lower bound on the exact raw gradient norm. [Componentwise checks](review.py)

At the nominal box corner d=(0.5,0.5,0.5,0.5), G−R=0.00205985, above the 0.002 per-fixture score criterion. The largest individual measured angle was 0.377958 radians. A one-wire 2π shift from zero leaves R at 1 and takes G to 0.00005172. Two displacements of length 1.25 on one or two wires give the same Gaussian value 0.676634 and distinct R1 values 0.657661 and 0.667614. These controls bound the interpretation of the observed agreement. [Witness values](numeric.json)

## Computational cost

For u distinct hidden vectors of width h, p edges and n wires, both methods can pool each endpoint once and score edges in Θ(uh+pn) time with a fixed bin-to-wire mapping. Both have an elementary reverse path of the same order. The timing follows native difference-before-wire-sum order, with a fixed 32-bin intermediate and four wires. After common projection, R uses four cosines, squares and a product per edge. G uses four squares, a sum and one exponential. Both operate on preloaded ordinary tensors. The exact formula has no simulation or fitted feature map cost.

On one logical CPU, the warm median from raw tensors through both role scores, Huber loss and the complete student raw VJP was **1.361 ms for exact R1 and 1.767 ms for Gaussian**. The paired exact/Gaussian time ratio had median 0.922 and range 0.389–1.295 across ten alternating blocks. Gaussian ran faster in four. This sample establishes no consistent component-time improvement. An end-to-end speed estimate would require transformer, head, optimizer and device measurements. Local score agreement alone supplies no error bound on an optimized language model. [All timings](timing.json) · [Timing method](timing.py)

## Reproduction

Producer evidence commit `5dceda7897ba8184ce0c017b7c971f4ba79e8b25`. Independent protocol and code commit `4ee0be861c80165ea57f50b5bc861d830e087c1a`. Use the project Python on the assigned worktree. Raw accession is the seven-file producer directory `artifacts/alt-lm-01-fit-replay`, manifest SHA-256 `2c789c477a11d94ad988843aad2b76629ed40c0edefaaab44b1f6bda93602b46`. The separate unseen-fit evaluation has its own custodian and independent scope. [Protocol](PROTOCOL.md) · [Review record](REVIEW.json)

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$raw = 'C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\alt-lm-01-fit-replay'
& $py -s -B -X utf8 workstreams/quantum_extensions/language_r1_approx_review/review.py $raw
& $py -s -B -X utf8 workstreams/quantum_extensions/language_r1_approx_review/timing.py $raw
```
