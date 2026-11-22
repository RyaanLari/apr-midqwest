# The fixed row-L2 coefficient passed the CPU strength gate

The full-student CPU gradient norm ratio had a median of **0.0518075662** against the registered inclusive band of 0.01–0.10. All four fit anchors had finite live gradients and passed their identity checks. Row-L2 changed the direction as well as the size of the original R1 gradient. The two auxiliary gradients had negative cosine on every anchor. The row-L2 gradient had near-zero alignment with ordinary CE/KD.

| Seed 209837 B4 | Owned targets | Native λ=.025 / base | Row-L2 λ=.025 / base | Cosine row-L2 vs native | Cosine row-L2 vs base |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 319 | 0.000541335 | 0.080312801 | −0.81610 | −0.00896 |
| 1 | 256 | 0.001293318 | 0.034842580 | −0.70656 | −0.00514 |
| 2 | 256 | 0.000188263 | 0.068772552 | −0.52934 | +0.00541 |
| 3 | 256 | 0.000600967 | 0.025085113 | −0.88023 | −0.01269 |

The peer used untouched seed-209837 initialization, the pinned corrected training tape, native first-window pair occurrences, and FP32 CPU teacher/student arithmetic. Each anchor used the same student and teacher forward for both auxiliary losses and the ordinary CE/KD loss, with the full parameter roster counted once. The CPU8 process took 46.312 s under its hard supervisor and used 2,098,012,160 bytes sampled job-tree working set and 2,427,543,552 bytes peak committed memory. The inner probe took 30.559 s. It ran zero optimizer updates and zero development scores.

The result measures strength and direction before applying an optimizer. It supports the next precision-matched GPU fit-only check. The CPU gate does not certify GPU gradients or learning quality. The ordinary arm's near-zero alignment is descriptive and did not affect this candidate's registered gate. The four fit anchors come from one training article and one initialization. [Prospective gate](PROTOCOL.md)

The immutable native return is be3c3b34bfd90121c2398ecb48a1357043f10746, under handoff/language-minilm-v1/peer/w2-l2-r1-pre/native. Its calibration.json SHA-256 is d55ac631f35b6c39d63b2a37f7cb6663f73ec0aa60c7b219c93e4c594bacec72. The independent field acceptance is b3f5d4f52d486f6a7d5f63317021e890fb759c2a under workstreams/quantum_extensions/language_row_l2_review/FIELD_REVIEW.json. [Local source and replay](REPORT.md)
