# EVAL-001 · independent evaluator and student-weight checks

**2026-11-22 UTC · A02 and A04.** The frozen CPU float64 reference passed all 13 tested loss paths. Across the eight student weights in each case, the largest absolute discrepancy from an independent numerical derivative was 1.42×10⁻¹⁰. The largest discrepancy in a controlled one-step parameter change was 3.08×10⁻¹². The next-token evaluator recovered all eight independently derived prediction events, including a real token equal to the padding ID. The deliberately defective implementations produced distinguishable errors.

## A04 · token identity, masks and denominator

The three synthetic validation documents have 5, 2 and 1 eligible targets respectively. Fixed context length 3, stride 2 and packed row width 8 force partial tails, overlap, document transitions and padding. A context-sensitive test model assigns target probability weight/22. The eight hand-enumerated weights are 3, 9, 4, 1, 2, 1, 12 and 2. Knowing these values and their document positions before running the evaluator makes it possible to test each token, as well as the total. The oracle neither calls the window planner nor reads its mask to compute these expected values. [Frozen input and expected probabilities](../../../research/protocols/EVAL-001-V1.json)

| Outcome | Observed value |
| --- | --- |
| Eligible tokens and total NLL | 8, 16.175007388834 nats |
| Token-weighted PPL | 7.552479527659 |
| Exponentiated unweighted mean of document NLL means | 8.064650627339 |
| Arithmetic mean of document PPLs | 8.286328500570 |
| Wrong shift / cross-segment visibility | Per-token NLL differs by up to 2.079442 / 1.504077 nats |

Both packed and unpacked correctly masked plans recovered identical hand answers. The exact-coverage check rejected dropping legitimate pad-ID tokens, inserting a padded target, recounting an overlap target, and deleting the tail. The public corpus audit function rejected both an NFC/newline-normalized cross-split duplicate and a shared cross-split source group. A same-split duplicate retained the expected document. These are distinct tests of token scoring and coverage. Unknown near duplicates and correctly honoring masks in a new model adapter remain separate issues.

For real-data scope, the existing authenticated public GPT-2 exercise at revision 607a30d783dfa663caf39e06633721c8d4cfcd7e found identical target identities for 93 tokens across six train/development excerpts and agreed with independent PyTorch scoring to 3.20×10⁻¹⁴ maximum per-token NLL difference in isolated windows. Its corpus, tokenizer and checkpoint manifests are independent supporting evidence and were not rerun here. Packed GPT-2 execution is a separately versioned adapter validation. EVAL-001 used no real test data or final holdout. [Corpus manifests](../../classical_baselines/language_sources/evidence.json) · [Pretrained model comparison](../../classical_baselines/language_model_check/README.md)

## A02 · isolated gradients, teacher state and paired updates

The independent oracle applies literal 4×4 matrices for the two-wire pure states, contracts reduced matrices explicitly for the first-wire Hilbert–Schmidt readout, and evaluates the classical objectives directly with NumPy. It does not import the implementation to compute expected losses or derivatives. It differentiates by central perturbations of each of eight network weights (step 10⁻⁵). The actual implementation uses CPU PyTorch autograd through the ordinary two-input linear student and named loss. For the three dense variants, semantically equivalent rows occupy different student and teacher positions, so both endpoint indices must be resolved separately. The tuple list includes a repeated pair. [Independent oracle and failure tests](../../../tests/test_evaluation_fault_oracles.py)

| Dense path | Isolated weight gradient norm | Maximum gradient error | Maximum on/off SGD error |
| --- | ---: | ---: | ---: |
| S01 one-block fidelity | 0.038070 | 1.89e-11 | 4.11e-13 |
| S02 two-block fidelity | 0.37680 | 1.42e-10 | 3.07e-12 |
| One-block first-wire HS | 0.037574 | 8.31e-12 | 1.80e-13 |

All tested dense paths plus linear, normalized Gram-row, cosine, RBF, polynomial, trig-r1, RKD distance, RKD angle, hard-label CE and temperature-scaled output KD passed the fixed loss, gradient and update comparisons. In each case the teacher's parameter gradient remained absent and its weights unchanged. Each isolated student gradient was nonzero. With LR 0.07, coefficient 0.31 and a shared base term, the weight difference between two cloned students agreed with −0.07×0.31 times the independently obtained isolated gradient. Raw metrics include loss, norm and all maximum errors by method.

| Seeded failure on each of the three dense paths | Discriminating evidence |
| --- | --- |
| Detached student / zero VJP | Forward value stayed correct. Maximum per-weight gradient mismatch ranged from 0.0177 to 0.210. |
| Forward-correct backward scaled to one quarter | All forwards stayed correct; each exceeded the frozen 10⁻⁶ gradient discrepancy floor. |
| Reused student's local row indices on teacher tensor | Both forward loss and student gradient changed on all three paths. |
| Live teacher target | Teacher weight gradient norms ranged from 0.0536 to 0.688. |

These conclusions apply to the explicitly named local CPU reference paths. The separate pinned third-party vision audit found the MerLin and Qiskit fidelity terms disconnected from student weights and the squared-cosine branch live when invoked. Its upstream trainer can skip that branch for task-plus-quantum-only settings. Those disconnected or skipped paths are excluded from this verified gradient set. MPS, approximations, future circuits and end-to-end trainer combinations require their own checks. [Third-party evidence](../../quantum_extensions/reports/SRC-002_P1.md)

## Reproduce and adjudicate

Frozen protocol `5a804d3456b0b6ee37ec1ea8be037270f5b12545`. Tested code `615f0810279886024f388cafce71ca10159bfc2c`, based on `dbf27b1c2f5e5e47e054e5cafbfd21e552185cb0`, with zero tracked changes at execution. The fixture used one CPU thread, Python 3.11.5, NumPy 1.26.4 and PyTorch 2.7.1+cu118. Fixture wall time was 3.790 seconds and process CPU time 2.000 seconds. Allocation used no GPU or paid compute. Peak memory and native tokens were unmeasured. The full repository suite at the code commit ran 84 tests, with 0 failures and 1 skip. No protocol deviations. [Raw hashes and execution record](../../../research/evidence/EVAL-001-V1.json)

```powershell
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 workstreams/reproduction/eval001/run.py --out artifacts/EVAL-001-V1-20261122-replay
```

The output directory must be fresh. Expected metrics.json SHA-256 is `8e25a17ff2df283673aaf873a09c9f27552da7d605164bf649a9efff1e6aa217`. This is synthetic numerical verification plus explicitly attributed prior public-data evidence. Proposed dispositions are supported for the **tested gradient paths (A02)** and the **frozen protocol and validated evaluator modes (A04)**, subject to independent review. Author training and exact paper tokenization, aggregate quality replication, held-out performance and new backends remain unresolved.
