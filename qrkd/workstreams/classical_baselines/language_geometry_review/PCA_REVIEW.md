# Independent review of W2-PCA-R1-PROBE

I reproduced the **geometry gate pass** on the three held-back fit batches. The PCA encoder exceeded twice native retained raw pair energy in all batches for both roles. All batches also met the registered residual and raw student-gradient checks. The teacher had four near-saturated scores out of twelve ordered occurrences, below the registered half-count cutoff. The outcome supports the separately proposed fit-only parameter-gradient check. Learning utility remains open. [Independent detailed receipt](pca_review.json)

| Held batch | Student native / PCA energy kept | Teacher native / PCA energy kept | PCA teacher/student residual RMS | PCA raw student Huber gradient L2 |
| --- | ---: | ---: | ---: | ---: |
| 34 | 1.029% / 6.148% | 0.469% / 98.101% | 0.734668 | 0.038441 |
| 73 | 0.780% / 6.888% | 0.549% / 98.130% | 0.735608 | 0.031632 |
| 115 | 0.584% / 9.910% | 0.200% / 78.894% | 0.716006 | 0.036665 |

## Independent calculation

Using the exact returned bases and authentic held hidden rows from a69940b, I projected the raw differences with a separate SVD range projector to reproduce squared energy. For kernel values and pullbacks I retained the released, signed PCA axes because rotating a four-dimensional basis generally changes the nonlinear kernel. The common exported centering cancels in pair differences. Both projectors have rank four and agree with the registered angle scale √(8/d) in their separate raw spaces.

I rebuilt 48 native and PCA role/edge scores from literal four-wire Ry gates and the open-chain CNOT order, preserving [01,12,01,23]. Complex-step differentiation on those literal states matched the explicit angle derivative within 2.14e−15, including all both-role scores. Thus I could independently pull the signed score and detached-teacher mean Huber derivatives back to the raw coordinates, agreeing with all retained gradient norms, row norms and signed directional moments within 2.78e−17. I also recomputed full-width cosine and its discrepancy on the exact same raw pairs. The remote parity record is a second check using Torch raw-input autodiff.

The teacher PCA angle magnitude exceeded π in **15 of 48** ordered edge-coordinate entries, including repeats, with a maximum of **20.4569 radians**. The student's maximum was 1.0466 radians with zero such entries. The teacher's PCA scores ranged from about 4.37e−7 to 0.2362. This substantial wrapping and low range coexist with the geometry gate pass. Passing the gate does not establish that the score reliably orders differences outside the principal interval. The score response checks use the raw hidden gradient, not the gradients of student model parameters or the final task objective.

## Independent custody and fitting scope

I reconstructed the prospective [10,52,94] / [34,73,115] split from enrollment, including the **749 unique fitting predictor keys**, no duplicate fit keys, and zero overlap with all 768 held B4 predictor owners or their article IDs. The 24 accessible held raw hidden rows are the four selected first-window rows per role and batch, with aligned keys and exact hashes. Held scoring uses 12 pair occurrences in each role, of which nine are distinct. The split is confined to fit data from the existing seed and checkpoints. It supplies no estimate of performance across seed, article or population draws.

The returned d×4 bases are orthonormal within 2.34e−15 and their sign conventions and numerical gap records agree with the prospective rules. The full original fitting archives remained in the CPU8 workstation custody. I reconciled all six archive references and the source and result hashes against the signed launch and completion records. I did not re-estimate the full 749-row means, covariance or PCA eigenspaces from local selected rows. Those empirical fit statistics are supported by the signed remote execution, while the held fit geometry was independently recomputed locally. The verified held arrays and frozen bases suffice for this review.

The remote run used 6.672 outer CPU-wall seconds, measured maximum sampled process-tree RSS 395,747,328 bytes, and zero model forwards or updates. No GPU or held-out score was involved. The already named full-parameter λ4 versus CE/KD check remains a separate stage.

~~~powershell
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/classical_baselines/language_geometry_review/verify_pca.py artifacts/pca-held-geometry-review.json
~~~
