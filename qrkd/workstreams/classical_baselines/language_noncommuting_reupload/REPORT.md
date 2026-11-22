# Ry–CNOT–Rz changes the kernel and gradient, and misses the predictive gate

The candidate had mean teacher predictive rank correlation **0.65714** against **0.66667** for the original global row-L2 R1. It improved on **2 of 6** windows, below the registered four, and missed the required mean gain of 0.05. The candidate and no-CNOT comparator gave identical teacher rank vectors in every window. All other gates passed. The nomination closes without a fresh fitting-gradient study. [Frozen protocol](PROTOCOL.md) · [Native measurements](measurement/result.json)

| Fit B4 | Original rank ρ | Ry–CNOT–Rz rank ρ | No-CNOT rank ρ | Candidate vs original weighted gradient cosine |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.77143 | 0.88571 | 0.88571 | 0.42607 |
| 34 | 0.71429 | 0.82857 | 0.82857 | 0.42253 |
| 52 | 0.82857 | 0.77143 | 0.77143 | 0.37920 |
| 73 | 0.14286 | 0.08571 | 0.08571 | 0.41534 |
| 94 | 0.71429 | 0.60000 | 0.60000 | 0.38563 |
| 115 | 0.82857 | 0.77143 | 0.77143 | 0.39953 |

The chain affected all 36 unique scores in each role above the FP64 tolerance. Maximum score changes were 0.02962 for the teacher and 0.02001 for the student. Median raw-gradient \(1-\cos\) was **0.59256** for the fixed weighted Huber using 01,12,01,23. Each of the six student raw gradients was finite and live. The candidate gradient norm was 0.060–0.622 times the original norm across these windows. Full-width hidden cosine had mean predictive rank 0.62857. These measures reuse one archived set of fitting features and the teacher's previous T=2 JS distances. They do not measure learning.

## Exact overlap, derivatives and CPU measurement

The original unit-scaled 32-bin normalization is unchanged. Each normalized bin contributes exactly once to either \(a_q\) or \(b_q\), and their sum recovers the original merged angles on all 32 unit impulses and every retained row. For an explicit witness, \(z=e_0\) and \(z'=e_4\) have the same merged angles and original fidelity 1. The new circuit puts the unit angle on Ry for one profile and Rz for the other, giving fidelity \(\cos^2(1/2)\). For \(z_\pm=(e_0\pm e_7)/\sqrt 2\), the disconnected circuit yields fidelity 1 because the phase acts on an unoccupied wire. The chain spreads the Ry amplitude, making the final wire phase relative and reducing fidelity to \(1-\sin^4(1/\sqrt 2)\). The synthetic run also used a full GHZ phase witness, with chain fidelity near zero and no-chain fidelity exactly one.

For a pair, let \(C_q=\cos(a_{x,q}/2)\cos(a_{y,q}/2)\), \(S_q=\sin(a_{x,q}/2)\sin(a_{y,q}/2)\) and \(P_q=e^{i(b_{x,q}-b_{y,q})/2}\). The staircase writes the input prefix parity at each output bit. Start at \((u,v)=(1,0)\) and update each wire using
\[
 (u',v')=\big((uC_q+vS_q)P_q,\ (vC_q+uS_q)\overline{P_q}\big).
\]
This accumulates same-input-bit Ry products for parity zero and one, with the correct relative output phase for each. The exact global score is \(|u+v|^2\), with derivative \(2\,\mathrm{Re}(\overline{u+v}\,d(u+v))\). Reverse differentiation also passes through the shared row normalization and both disjoint sums. Repeating 01 accumulates both adjoints and the teacher stays detached. [Exact transfer and dense source](circuit.py)

Against explicit complex dense states the worst FP64 errors were 1.11e−15 in score, 2.98e−19 in weighted raw-hidden VJP and 1.63e−17 in signed raw score VJP. FP32 errors were 6.56e−7, 1.18e−10 and 7.45e−9. Directional dense finite differences differed by at most 1.42e−13. The exactly-zero and epsilon-straddling rows passed scaled derivative checks. The raw archive retains all 1,536 coordinates for each original and candidate weighted FP64 gradient and each candidate signed VJP, with 18 verified member hashes. [Raw gradient arrays](measurement/raw-gradients-fp64.npz)

| Matched FP32 workload | Transfer forward / backward median ms | Dense forward / backward median ms |
| --- | ---: | ---: |
| One real window, four ordered pairs per role | 5.490 / 5.219 | 3.699 / 3.037 |
| Six real windows, 24 ordered pairs per role | 8.541 / 8.116 | 5.731 / 4.193 |

These are 61 alternating CPU1 measurements after warmup on the same weighted objective, with role pooling and teacher evaluation charged. On six windows the transfer was about 1.49× slower forward and 1.94× slower backward. Its forward p10–p90 was 5.747–24.040 ms versus 4.055–19.044 ms for dense. The measured result includes implementation overhead at four wires. The mathematical transfer uses \(O(VD+(V+P)n)\) work and two running complex amplitudes per pair for \(V\) endpoints, \(P\) pairs, \(D\) raw features and \(n\) wires. This implementation retains \(O(Pn)\) transfer quantities for backward. Explicit dense evaluation stores \(O(V2^n)\) states and evaluates each overlap in \(O(2^n)\). There is no device benchmark, training or hardware claim.

PID 19416 ran with one thread and CPU1 affinity. It took 8.412 s after measured start and peaked at 357,330,944 process working-set bytes across all phases. No weights, logits, updates, new scores or CUDA were used. Source was frozen at 31a8fc6649da380c0d104f2c4cf08a18e9da79db. Result SHA-256 is fc3c826ab5f90300fce6c44ce41fc4fbec7e5e5fbdd680464b5a7b45526855a5. [Process receipt](measurement/START.json)

Replay with the project interpreter and a fresh directory under the assigned packet.

~~~powershell
python -s -B -X utf8 workstreams/classical_baselines/language_noncommuting_reupload/measure.py --output <fresh-directory>
~~~
