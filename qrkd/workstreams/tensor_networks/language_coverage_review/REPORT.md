# W2-COVER-R1 independent correctness review

**The occurrence-weighted R1 adapter passed.** The production gradient across all 30,339,456 unique student parameters matched an independently derived raw-coordinate gradient propagated through the real student. On the first LU1 B4, the maximum absolute error was 8.32×10⁻⁸ and relative L2 error was 4.70×10⁻⁷. Four uneven synthetic rows separately distinguished the intended denominator from averaging row means. This recommendation applies to the adapter at `9f77d76c0e93ac4c2cbb9df4c74db68fb94f1de3`. [Signed review](REVIEW.json) · [Measurements](checks.json)

| Check | Observation |
|---|---:|
| Four distinct synthetic articles, valid occurrence counts | 0, 2, 3, 4 |
| Correct λ4 logical loss, 9 ordered occurrences | 0.1729830209 |
| Wrong equal mean across all four row means | 0.1066381584 |
| Wrong equal mean across the three active rows | 0.1421842112 |
| Wrong result after deduplicating the repeated edge | 0.1569610218 |
| Independent signed raw derivative vs centered difference, absolute error | 2.66×10⁻¹² |
| Production vs independent uneven value / maximum signed raw VJP error | 3.02×10⁻⁸ / 1.79×10⁻⁹ |
| All four windows have zero edges, loss and raw gradients | Exactly zero |
| Real LU1 batch, targets / ordered edges | 319 / 16 |
| Full objective error / weighted relation error | 1.36×10⁻⁷ / 1.75×10⁻⁹ |
| Ordinary-KD maximum gradient error | 0 |

The reference maps every raw hidden row to four angles using 32 fixed bin means and the scale 1/√32. It evaluates the product of four squared half-angle cosines. Its analytic derivative on the left endpoint at wire q is −sin(aq−bq)/2 multiplied by the three other squared cosines. The opposite endpoint receives the negative. A per-edge clipped residual and the common factor 4/M propagate both contributions back through each bin mean. Both copies of edge (0,1) participate. A window with zero eligible edges owns its token loss and contributes zero to the relation sum. Teacher and student use separate widths. The synthetic banks used 160 and 96 coordinates and the real models used 768 and 384. [Independent scalar oracle](oracle.py) · [Registered equation](PROTOCOL.md)

The candidate preserves the preceding native teacher/student forwards and composes each row's mean Huber into the ordinary native scalar with multiplier 4·|Ew|/M. It calls the unchanged ordinary-KD path for coefficient zero. The real test checked identical full-vocabulary CE and temperature-2 KD sums, β=0.5, 127+64+64+64 unique targets, teacher gradient absence, four native edges on each row and an unchanged student weight digest. The independent oracle produced zero signed derivatives for padded and unselected positions, including perturbed artificial contents. The four-article comparison checked every returned endpoint against its original row ID, token ID and owned predictor position. Perturbing future token IDs left each model's earlier hidden vectors bitwise unchanged while substantially changing the affected suffix. Pairwise training can couple two valid predictor positions in a row. This test concerns autoregressive hidden and target ownership, not gradients independent of a subsequent supervised pair endpoint. [Executable checks](check.py)

## Effective strength on the fixed batch

| Full-model gradient statistic | Sparse first-window R1 | All-window R1 |
|---|---:|---:|
| Relation L2 at λ4 | 0.512727 | 0.272560 |
| Relation L2 / ordinary-KD L2 (5.919687) | 8.661% | 4.604% |
| Signed cosine to ordinary KD | −0.031528 | −0.030392 |

At the fixed coefficient, the covered relation had 0.531590 times the sparse relation norm and their full-parameter cosine was 0.484875. The four globally weighted row contributions had norms 0.128182, 0.134695, 0.079906 and 0.248972. Changing which windows contribute altered direction and effective strength on this batch. Neither a fitted calibration nor a model-quality conclusion follows. The second execution matched the first numerical results from the exact committed candidate bytes. [Strength and signed direction receipt](strength.json)

## Scope and custody

The independent mathematical protocol was committed at 8be1732 before candidate inspection. The production SHA-256 was `4ac4d4aa272712f7c3abf8c3329b2f5fe5a52309645bd67aba0985d5d559b119` in both the precommit CPU test and the final Git blob. Seed 209837, complete tape `c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513` and student initialization `d97ad46b1a126d047460fd14e789bc6bba40b54491895d5ad6d89e1fc7d110dc` were independently verified. One distinct registered B4 was evaluated twice on CPU6. Measured in-process times were 50.755 and 55.881 seconds, within the 180-second combined model budget. Maximum process working set was 1,990,565,888 bytes. Zero parameter updates, GPU runs and development scores occurred. Executions ran from 4f3acb5 and 1addc7a. [Initial receipt](checks.json) · [Committed-source replay](strength.json)

The governing registration at 0ca0d7dff6a447d45a6224726a1b24cef742626e limits a possible fit to one new arm, **900 outer GPU-seconds**, 127 updates and 32,976 fit targets. The sole remote owner must wait for unconditional MiniLM to become terminal and receive the separate coverage release. This review signs the mathematical adapter and dry CPU backward path. The remote launcher, recovery behavior, AMP execution, complete fit clocks and evaluation results need their own receipts. The primary study compares paired per-article NLL on the same 28 articles / 118,080 targets, with the fixed 26 articles / 115,741 target sensitivity. Report COVER−KD and COVER−sparse-R1 at the exact ±0.02 nats/token practical resolution, all leave-one-article-out differences, and the one-seed limitation. A gain meeting the registered KD magnitude and all-negative leave-one-out requirement is the prerequisite for the coverage-matched B4 MiniLM comparison. Repeatability requires the matched-alternative evidence specified by the registration. [Exact registration binding](REGISTRATION_BINDING.md)

For a synthetic-only replay omit `--artifacts`. The following CPU command repeats the frozen real batch from this repository using the project environment. Its output path must be writable. The optional `QRKD_CIRCUIT_NATIVE_ROOT` locates the local Git-verified native de70cf1 source tree.

~~~powershell
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/tensor_networks/language_coverage_review/check.py 9f77d76c0e93ac4c2cbb9df4c74db68fb94f1de3 --artifacts C:/Users/Ryaan/Desktop/qrkd/artifacts --out $env:TEMP/w2-cover-independent.json
~~~
