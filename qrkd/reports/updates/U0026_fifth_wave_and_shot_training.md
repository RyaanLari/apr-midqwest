# Fifth wave | 22 November 2026

SHOT-002 is the 30th accepted parent task and supports F02 within its registered simulation and learning scope. The campaign has 15 supported questions, 13 open, D01 inconclusive and F05 resource-blocked. Independent replay and signed findings entered the canonical tree at `d41b5a5f5965e03d1d9fb93a5616a0fb6faa9989`. [Campaign decisions](</C:/Users/Ryaan/Desktop/qrkd/state/campaign.json>)

## Finite-shot student training

The experiment completed 148 fits and 14,624 real optimizer updates on CPU. Independent review recovered six bit-identical training endpoints across 408 replayed updates. The study simulated Pauli counts for a first-wire Hilbert–Schmidt relation and compared student quality against the exact relation and a matched Gaussian sampler. All quality measurements use development cohorts. [Producer report](</C:/Users/Ryaan/Desktop/qrkd/workstreams/experiments/reports/SHOT-002_T1.md>) · [Independent training review](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reproduction/reports/SHOT-002_review_R1_20261122.md>) · [F02 decision receipt](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reproduction/shot002_review/F02-REVIEW.json>) · [Measured quality and update figure](</C:/Users/Ryaan/Desktop/qrkd/artifacts/shot002-t1-analysis/training-quality.png>)

| MNIST simulated shots per setting | Sampled minus exact accuracy (percentage points) | Simultaneous 95% interval | Registered ±1 pp quality result |
| ---: | ---: | ---: | --- |
| 64 | +1.398 | [−2.571, +5.367] | Unresolved |
| 1,024 | +0.812 | [−1.518, +3.141] | Unresolved |
| 16,384 | +0.055 | [−0.477, +0.587] | Inside both bounds |
| 65,536 | +0.134 | [−0.782, +1.051] | Excludes material loss |
| 262,144 | +0.067 | [−0.354, +0.488] | Inside both bounds |

The two passing MNIST budgets model approximately 1.30 billion and 20.77 billion shots per fitted student when measurement settings across the trajectory are charged. The five-dose simultaneous intervals are not monotone in this eight-seed experiment, so they establish no minimum sufficient budget. On the three-seed WikiText-2 experiment, all five budgets met the ±0.02 nats/token quality margin over 552 development targets. At 64 shots the sampled relation was worse than the exact relation by 0.000412 nats/token, with a simultaneous harm interval of 0.000294 to 0.000530. The exact relation was also worse than the CE anchor by 0.000441 nats/token on this short dose. All separately reported nominal sampled-versus-Gaussian intervals included zero. Actual device costs and protected or full-dose performance remain unresolved. Physical shots were zero. [Seed-level outcomes](</C:/Users/Ryaan/Desktop/qrkd/artifacts/shot002-t1-analysis/summary.json>) · [Independent shot accounting](</C:/Users/Ryaan/Desktop/qrkd/artifacts/shot002-t1-analysis/independent-counts.json>) · [Figure input hashes](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/retained/shot002-t1-analysis.json>)

## The other five accepted tasks

| Task | Reviewed finding and boundary |
| --- | --- |
| SUR-001 | The only qualifying surrogate cost 75.65 ms per measured update versus 51.51 ms for the exact implementation. No sustained cost crossover on the tested workload. [Surrogate update](U0020_surrogate_and_first_wikitext_trial.md) |
| APX-002 | Equal kernel value gave opposite first Adam moves under the specified objective. D02 is supported. D01 is inconclusive on preserving a positive learning benefit. [Independent approximation and optimizer findings](U0023_approximation_noise_and_corrected_scoring.md) |
| SHOT-001 | Independent first-wire replay passed its diagnostic tolerances at 65,536 simulated shots per setting on MNIST and 16,384 on WikiText-2. Global two-block fidelity missed the strict per-pair gate at the initial checkpoint. [Finite-shot diagnostic report](U0022_third_hour.md) |
| NOISE-001 | F03 covers the local compilations and declared simulated channels. Inverse readout correction raised gradient RMS error at the low-shot projected line cell. [Compiled noise findings](U0023_approximation_noise_and_corrected_scoring.md) |
| EXT-006 | E05 covers source-aware teacher-cache reuse across three tested CNN architectures. Matching endpoint tensors and lower target-service cost coexisted with a slightly longer full lifecycle on the shifted view. [Cache reuse findings](U0023_approximation_noise_and_corrected_scoring.md) |

## Corrections, continuation and resource state

- A04 was restored on corrected source groups after the original IMDb overlap. The independent 93-prefix CPU FP64 replay passed. The archived FP32 path exceeded its frozen logit limit on both splits. [Corrected evaluator evidence](U0023_approximation_noise_and_corrected_scoring.md)
- EXT-004's initial physical-row roster was invalidated before learning. The rebuilt version and its fixed overlap sensitivity were registered before outcomes. The existing P1 cohorts passed a separate physical-row recheck. [Roster fault and staged BASE audit](U0024_mnist_roster_indexing.md) · [Rebuilt roster scope](U0025_fourth_hour.md)
- SUR-002 remains under review. REV-002 froze its new disjoint training, derivative-probe and quality cohorts and six paired seeds before disclosure of SUR-002 student quality. Both the independent held-out trajectory study and its release gates remain prospective. [Independent protocol](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/rev002/PROTOCOL.md>) · [Frozen enrollment](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/rev002/enrollment.json>)
- The GPU handoff has a restart witness. REP-001 advanced from step 99 to 859 under the same registered identity, with verification of seven Adam counters and all 760 ordered batch draws. The paused BASE language R1 slot-two trial at seed 104759 retains step 84 and 21,715 owned training targets for continuation. Neither is a new protected outcome. [Restart witness](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/REP-001-restoration-99-859.json>) · [Continuation state](</C:/Users/Ryaan/Desktop/qrkd/state/CONTINUE.md>)

At 08:42:16 UTC the native Goal recorded 10,638,827 tokens against its configured billion, with 989,361,173 remaining on that counter. The last observed provider window reported 57% use at 08:27. Absolute provider quota is unknown. The next scientific priorities are reviewed surrogate results, continued matched and protected evaluation under their release gates, and the measured feasibility of the registered language panel. [Budget and provider observation](</C:/Users/Ryaan/Desktop/qrkd/state/budget.json>) · [Live jobs](</C:/Users/Ryaan/Desktop/qrkd/state/jobs.json>)
