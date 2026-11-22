# Independent reading of the QRKD manuscript versions

The two manuscripts give different fidelity circuits and different fidelity results. The revised language-results paragraph retained three QRKD-Q perplexities and a normalized mean from arXiv v1. The revised ablation descriptions also conflict with the weights in its own appendix. All conclusions here concern source provenance.

## Source identities and checks

Reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0` inspected the papers on 2026-11-22 UTC before receiving the producer's final inventory. The arXiv submission history lists v1 on 2025-08-18. The SHA-256 of its 1,815,488 PDF bytes is `e611f646dc86fb99b473cfcd242f879cfee8c9f538518882bcaf1da59f8e7ca3`. The 339,736-byte HTML has SHA-256 `adf886aa61e77435d8a3deeca42069572648e592561d4cce267bb9b44d95b57f`. I inspected rendered PDF pages 8 and 16 in addition to the HTML. [arXiv v1](https://arxiv.org/pdf/2508.13054v1)

I read the indexed text of the named OpenReview PDF at Eqs. 8–10 and 14, Tables 1–6 and Appendix C. The live PDF returned HTTP 403 and the indexed screenshot service returned a cache miss. This reviewer has no hash for those PDF bytes. The PMLR record links forum SZZPszqRiU and identifies volume 322, pages 212–234. Its linked PDF returned 404. Equality between the OpenReview file and the proceedings text remains unresolved. [OpenReview revision](https://openreview.net/pdf/bc5f6bd8a38eff58202267a3b25945d11244ef43.pdf) · [PMLR record](https://proceedings.mlr.press/v322/liu26b.html)

| Item | arXiv v1 | Indexed OpenReview revision |
| --- | --- | --- |
| Circuit | Eq. 15 displays one local Ry block followed by one open-chain CNOT staircase | Eq. 8 repeats the entire block. Section 4.1 and Appendix C give two repetitions for fidelity and one for projection |
| Index convention | The literal one-based Eq. 15 skips entries 1 through n. Fig. 3 visibly starts with 1 through n, then n+1 through 2n, and applies CNOT 1→2 before 2→3 | Eq. 8 retains the index offset. The indexed text does not resolve Fig. 2 visually |
| Kernel alignment | Eq. 9 sums Huber discrepancies between student–student and teacher–teacher kernel values at the same pair. Eq. 8 illustrates the trace product of two first-qubit reduced states | Same relations in Eqs. 10 and 9, respectively. The projected formula is presented as a representative choice |
| MNIST full QRKD test accuracy, Table 1 | 95.38 ± 2.00% | 95.46 ± 1.32% |
| CIFAR-10 full QRKD test accuracy, Table 2 | 65.70 ± 0.31% | 65.58 ± 0.43%. The scratch mean is 65.59% and the gain cell is +0.01 percentage points |
| FQK QRKD-Q normalized mean PPL, Table 3 | 1.4015 | 1.4007 in the table and 1.4015 in nearby prose |
| PQK QRKD-Q normalized mean PPL, Table 4 | 1.4056 | 1.4056 |

The normalized means reproduce from the three displayed per-dataset ratios. The revised Table 3 lists a normalized gain of 0.0866. Subtracting QRKD-Q from FT in each dataset and averaging the teacher-normalized differences gives a rounding interval of [0.085983, 0.086098], allowing ±0.00005 for each printed PPL. The gain cell lies outside it. In revised Table 2, rounding the two test accuracies to two decimals can move the full-minus-scratch difference into [−0.02, 0.00] percentage points. That range cannot round to the reported +0.01. Source-reported display precision and descriptive uncertainties provide no paired training runs or confidence intervals. [Arithmetic output](../src001_checks.json) · [Indexed source cells](../src001_revised_cells.json)

## Settings that affect learning

Both appendices specify Adam, LR 0.001, batch 64 and 10 epochs for the CNNs, and AdamW, LR 0.00005, batch 4 and three epochs for GPT-2. The Huber sum in the equations leaves its training reduction and threshold unresolved. Eq. 1 displays temperature-softened teacher and student probabilities and KL without an explicit temperature-squared factor. In the weight tables, QRKD-Q retains both task and KD terms. Weight ω is zero for A and D in both versions. The revised prose assigns quantum loss to A and D and gives four qubits in their table columns. If the weights govern training, the derivative of the quantum term is identically zero for A and D. Only an executable implementation, configuration and independent gradient check can settle the experiment. [v1 Appendix C](https://arxiv.org/html/2508.13054v1#A3) · [Revised Appendix C, pp. 17–19](https://openreview.net/pdf/bc5f6bd8a38eff58202267a3b25945d11244ef43.pdf)

The CNN samples are group averages over 16 examples, yielding four representative vectors. MNIST selects four of 16 pairs, whereas CIFAR-10 uses all 16. The teacher language tensor (4,512,768) reshapes to 49,152 width-32 chunks. The student width 384 gives 24,576 chunks under the same operation. A shared flat row index can therefore refer to different tokens. The exact correspondence, reduction, masks, checkpoint initialization, precision and run-level uncertainties cannot be recovered from these facts. [ArXiv v1, Appendix C and Section 4.1](https://arxiv.org/html/2508.13054v1#A3)

The third-party MerLin repository's vision README and loss module at `f61fb9a3839f219aaee3ec7b63dad9176b5fcfd0` have respective SHA-256 values `7d23b93f7730c0dd677f85f5d1c69fc9ed5b7b6226abe7c162f8ea7080aa2603` and `3c1b30d53365880976544fbb9fedf90602a93e2b37d318b2ab5f2c8c791f1924`. The README names normalized-feature, MerLin and Qiskit ZZ kernels. Lines 156 and 176 detach student features in the last two paths. Execution belongs to SRC-002. Newly designed maps and repaired implementations require their own identities. [Third-party source](https://github.com/merlinquantum/reproduced_papers/tree/f61fb9a3839f219aaee3ec7b63dad9176b5fcfd0/papers/QRKD)

## Reproduce the reading

The following commands reproduce the v1 extraction and rounding check from code commit `4338ac5eeebb49663d9d4bd23ec3d2a5a4e73883` on Python 3.11.5 with beautifulsoup4 4.12.2. Against the clean code commit the checker completed successfully between 04:39:36.746 and 04:39:37.321 UTC on 2026-11-22, under parent shell PID 20748. The result file's SHA-256 is `46066daccc22a89cbf62dc98a93d60462550de5570c194e22d3cb281461919ce`. No model training, holdout access, tuning or hardware execution occurred.

```powershell
New-Item -ItemType Directory -Force workstreams/reviewer/cache
curl.exe -fLsS -o workstreams/reviewer/cache/arxiv-v1.html https://arxiv.org/html/2508.13054v1
curl.exe -fLsS -o workstreams/reviewer/cache/arxiv-v1.pdf https://arxiv.org/pdf/2508.13054v1
C:/ProgramData/Anaconda3/python.exe -X utf8 workstreams/reviewer/check_source.py
pdftoppm -f 16 -l 16 -singlefile -png -r 110 workstreams/reviewer/cache/arxiv-v1.pdf workstreams/reviewer/cache/v1-p16
pdftoppm -f 8 -l 8 -singlefile -png -r 95 workstreams/reviewer/cache/arxiv-v1.pdf workstreams/reviewer/cache/v1-p8
```

The revised comparison uses the separately recorded transcription and section locators. The live access restriction limits future retrieval of that version. The acceptance review follows comparison with the producer's committed artifacts.
