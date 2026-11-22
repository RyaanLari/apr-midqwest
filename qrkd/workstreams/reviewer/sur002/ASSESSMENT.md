# Independent review of SUR-002

All 450 files in the canonical raw directory matched the producer inventory. The committed pre-quality seal covers 381 files, including all 132 completed trained students, paired tapes and landmark refreshes. Every one of 16,896 update records recovered the stated training loss from its components. Each of 54 charged online refits, plus 54 separately timed diagnostic refits, used the first eight examples from each of the two actual preceding training batches. Frozen maps and refits incurred 65,536 live landmark cross-kernel values per student fit at width 16. Online refits consumed a further 1,536 exact Gram entries per trajectory.

I compared all 405,504 correctness indicators with the original physical training-source MNIST labels. A standalone functional CNN reproduced 1,638 predictions from nine sealed students and both views with exact individual CE values on the tested tranche. Two separate learned-MLP states yielded another 162 matching physical predictions. Independent gate matrix and Nyström calculations reconstructed 4,608 value evaluations and 1,769,472 raw input partials. Alternating-sign symmetric perturbations matched within 5.53e-9. The scattered Huber gradient accounts for repeated row occurrences in the 64-pair panel. The supplemental learned-MLP fixture evaluated its own raw-feature map on held-out checkpoints.

The six primary comparisons use six paired seeds and ±1 percentage point. Strict TOST results on 1,536 held-back development images are below. Recalculation on the previously registered 1,531 source-lineage subset gives the same six classifications.

| Tested workload | Individual | Six-comparison adjusted |
|---|---|---|
| native_clean / NY16 | within | within |
| native_clean / ONLINE16 | within | within |
| native_switch / NY16 | unresolved | unresolved |
| native_switch / ONLINE16 | unresolved | unresolved |
| wide_switch / NY16 | within | within |
| wide_switch / ONLINE16 | within | unresolved |

Fixed Nyström passed the full final value, raw-Jacobian and shared-row Huber gates in zero of 18 deployment cells. Past-only online refresh passed three of 18. The learned MLP passed zero of 12. On the wider switch, all six fixed Nyström students had kernel RMSE above .02, averaging .3664, while their adjusted paired accuracy interval lay inside ±.01. The six MLP student-gradient errors averaged .736 under native clean and .977 under wider switch. The per-method trajectory, architecture, shift and numerical criterion all matter.

Charging measured whole-train costs, the paired 95% marginal-time intervals for fixed and rolling Nyström all span zero. Setup-inclusive positive break-even estimates there depend on uncertain savings. The learned MLP saved 2.36 s [0.89, 3.83] native-clean and 3.73 s [1.79, 5.68] wider-switch versus the matched fastest exact route. Charging target search, model loading and bank acquisition yields integer point break-evens of 9 and 6. The larger whole-survey sensitivity gives 58 and 37. Plain KD remained cheaper at roughly 8.37 and 8.95 s, versus 10.88 and 10.67 s for MLP. These numbers describe a shared CPU host and one fixed-dose image workload. The common CE/KD term can dominate utility at a .025 relation coefficient.

Each task and question receipt covers these measured conditions. The nominal 8192-image P1 fit selection yields a 2048-example tape per seed at 128 updates of 16. Evidence on one dose, weak or low-accuracy students, six seed pairs, one digit corpus and two views cannot establish broader equivalence. Separate DEV enrollment overlaps later EXT discovery by 789 image groups. The 1,531 sensitivity removes five known upstream feature-model images. A separate REV-002 investigation uses fresh configurations and disjoint groups, fixed before these outcomes were viewed.

The three independent calculations run from the reviewer checkout with the canonical project root and retained raw SUR-002 directory. Use outcomes.py and alternative.py in the scientific Python environment. Run native.py and mlp.py with the project PyTorch environment, one CPU thread, -s -B -X utf8. The raw directory is the only argument to alternative.py. The canonical retention ledger SHA-256 is 1cff2f09222ba3f6b11693082cb113ac55157918e69afed481ab1a97abcf63bc.
