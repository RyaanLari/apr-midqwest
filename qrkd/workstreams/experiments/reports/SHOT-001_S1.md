# SHOT-001 S1 — Simulated shot requirements for kernel and gradient resolution

November 22, 2026 UTC. F02. On the retained feature banks, ideal first-wire Hilbert–Schmidt estimates cleared the frozen joint numerical threshold at 65,536 shots per setting for MNIST and 16,384 for WikiText-2. Four-wire R2 fidelity missed the per-pair gradient requirement at every tested setting count up to 65,536, even where the batch gradient was close to exact. Neither experiment measured the effect on student training or used physical hardware. [Protocol](../../../research/protocols/SHOT-001-S1.md) · [Selection seal](../../../artifacts/shot001-s1/selection-seal.json)

## Measurement and resolution

Each tape uses the first 64 semantically matched BANK-001-B1 pairs. The MNIST adapter flattens one image's native spatial activations, while the WikiText-2 adapter takes 32 ordered bin means from each named token's final hidden representation. Both pair objectives use the accepted interleaved four-wire Ry sum. We sampled Bernoulli all-zero returns for fidelity and X, Y, Z first-wire marginal means for projected HS. Matched repeated rows shared measurement outcomes with their corresponding pairs. Derivatives shift one rotation occurrence at a time and sum repeated feature contributions before the raw-feature chain rule. The independent numerical route matched dense values and raw pair and Huber VJPs to within 2.00e-15 absolute. [Artifacts and run identity](../../../research/evidence/SHOT-001-S1.json)

The table reports the worse calibration checkpoint for each metric. Two independent seed blocks used 128 replicates per cell and budget, with calibration opening only validation and the audit also opening a disjoint late checkpoint. The resolution gate applied .01 to the pooled 95th percentile of each role's absolute kernel error and .10 to the student per-pair relative gradient error, along with .95 directional-cosine and batch gradient limits. The teacher was frozen. [Budget curves](../../../artifacts/shot001-s1-analysis/shot-budget-curves.png) · [Underlying CSV](../../../artifacts/shot001-s1-analysis/shot-budget-curves.csv)

| Domain | Measurement | Shots/setting shown | Kernel absolute p95 | Pair gradient relative p95 | Batch gradient relative RMS | Modeled cold shots |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | Fidelity R2 | 65,536, no pass | 0.0025 | 0.166 | 0.82% | 142.61 M |
| MNIST | First-wire HS R1 | 65,536 | 0.0037 | 0.052 | 0.90% | 266.01 M |
| WikiText-2 | Fidelity R2 | 65,536, no pass | 0.0029 | 0.168 | 0.90% | 142.61 M |
| WikiText-2 | First-wire HS R1 | 16,384 | 0.0076 | 0.046 | 2.33% | 51.90 M |

The independent seed audit reproduced both p1 selections on both validation checkpoints and the disjoint late checkpoint for each domain. For R2 at 65,536, the independent audit again failed the per-pair relative error threshold at MNIST step 0 and both WikiText validation steps. R2 passed this gate at 65,536 on both late tapes, which shows sensitivity to the specific checkpoint and pair bank. A low batch error can coexist with a large relative error on some constituent pair derivatives. APX-001 motivated the per-pair threshold. SHOT-002 must test whether that threshold is needed for learning, alongside lower-budget stress arms. [Independent audit](../../../artifacts/shot001-s1-analysis/analysis.json)

## Bias, covariance and cache reuse

For a true [0,1] kernel and Huber δ=1, the exact loss is quadratic in the teacher/student difference. Two independent residual estimates give an unbiased product estimator for this loss. Bernoulli fidelity's plug-in gradient is already unbiased under independent shifted counts, despite the upward squared-residual loss bias. In the exhaustive two-shot control, true loss .174050 gives a plug-in mean .255525 and independent mean .174050. For projected WikiText at q=2, 10.35% of plug-in residuals exceeded the unclipped branch. The projected plug-in loss bias was +.19346 ± .00818 Monte Carlo halfwidth versus +.01317 ± .01639 for the independent estimator. Independent sampling charges an extra opposite-endpoint marginal block and an extra twin when estimating a projected self pair. [Synthetic controls](../../../artifacts/shot001-s1/controls.json) · [Low-shot audit](../../../artifacts/shot001-s1/audit-wikitext-validation-002-p1.json)

The shared-row covariance probe measured .00089332 ± .00008303 SE against the analytic .00090004. Independent pair samples would give zero. At 1,024 shots, matched conditional Gaussian variances gave aggregate gradient errors close to the physical-route simulation, including WikiText p1 relative RMS .0910 versus .0925 averaged across the two independent audit checkpoints. At q=2 the Gaussian control had different clipping fractions, consistent with its unbounded outcome support. [Audit and Gaussian comparator](../../../artifacts/shot001-s1-analysis/analysis.json)

For the qualifying reference p1 tapes, warm student work still costs 241.83 M modeled shots for MNIST and 47.19 M for WikiText-2 per update. A cached measurement remains appropriate only for truly identical detached teacher inputs and measurement settings. In the q=1,024 frozen-tape ten-update diagnostic, the cached/reestimated ratio of averaged raw-gradient RMS error was 1.009 for MNIST p1 and 1.501 for WikiText p1 across 32 independent target episodes. Ten averages do not remove the error from a shared cached teacher draw. [Cache diagnostic](../../../artifacts/shot001-s1/warm.json)

## Execution and handoff

The first control run exited 1 before opening bank features. Its analytic covariance agreement passed, while the zero-covariance separation was below the prespecified five-SE criterion. A documented, pre-bank variance-power amendment used four times as many independent synthetic replicas with the same criterion. PID 23196 then completed all 30 cells, exit 0, in 139.02 s wall and 62.05 s CPU on one logical CPU. Windows peak working set was 373,628,928 bytes. The 765,641,073,152 modeled ideal preparations describe the full simulated search, including controls. Binomial count draws computed them without physical shots. [Completed manifest](../../../artifacts/shot001-s1/manifest.json) · [Retained failure](../../../artifacts/shot001-s1-first/manifest.json)

Source fb2f3f86ea548be63fd974897e19d9adc5bf3977. The candidate handoff fixes the selected p1 estimators, equal-setting Gaussian controls, corresponding exact kernels and diagnostic budgets before any downstream student endpoint. The learning claim is open and independent review is pending. [SHOT-002 candidate recipe](../../../configs/experiments/shot001_s2_candidate_submission.json)

~~~powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/experiments/shot001/run.py --canonical C:/Users/Ryaan/Desktop/qrkd --logical-cpu 1 --output artifacts/shot001-s1-replay
& C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/experiments/shot001/analyze.py artifacts/shot001-s1-replay artifacts/shot001-s1-replay-analysis --plot
~~~
