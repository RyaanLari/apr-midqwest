# Milestone 1 WikiText-2 fallback result

All four fixed-dose WikiText-2 development fits completed on the NVIDIA GeForce GTX 1650 with Max-Q Design on November 22, 2026. Each student completed 127 of 127 optimizer updates. The paired trig R1 minus KD effect was −0.000066010 nats per token for seed 104729 and +0.000025399 for seed 104759. The two effects have opposite signs and are small at this training dose. This panel covers two paired development seeds.

| Seed | Native family and slot | Owned fit targets | Owned dev targets | Mean dev NLL | Dev PPL | Fit and dev wall (s) | Launch to checkpoint seal (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 104729 | ordinary_kd 3 | 32,812 | 129,276 | 8.279727269 | 3943.118824 | 320.903778 | 363.044 |
| 104729 | trig_r1 0 | 32,812 | 129,276 | 8.279661259 | 3942.858548 | 312.951666 | 677.158 |
| 104759 | ordinary_kd 3 | 32,805 | 129,276 | 8.262814044 | 3876.988781 | 319.733095 | 997.690 |
| 104759 | trig_r1 0 | 32,805 | 129,276 | 8.262839443 | 3877.087254 | 368.057917 | 1366.575 |

The native process ran from 09:35:44.887 to 09:58:31.470 UTC. It measured 1,366.594 s all-in, with 26.101 s of current shared setup. The shell observed exit 0 at 09:58:32.744 UTC. Registered cold accounting is 1,372.380 s, the four native fit and development times plus one shared preparation charge including 24.633 s of historical same-device calibration. The current invocation reused that verified calibration with zero new calibration updates. The terminal GTX observation showed zero compute processes, 0 MiB allocated and 0% utilization.

## Evidence and replay

The run applies the frozen source de70cf1dd6c0f57ef59455a8eefe5c493c5d722e through launcher ab334522e5d45afd4f32d80e20bd5417b69edc32. The original desktop request returned zero fits and custody transfer 136f14fc143549c96b63ed0e7942581c57a29d0f assigned all four to this device. The seven input files were byte-verified against cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef. The execution id is wikitext2-4080-four-v1-gtx1650-fallback-r1. [Pinned commands and runtime details](GTX_FALLBACK.md)

The audit verified each native trial id, dose, checkpoint archive SHA and per-document development denominator, re-summed NLL and recomputed perplexity. Within each pair, the exact initialization, frozen teacher tensor, ordered fit tape and development owner hash match. All 254 trig R1 updates logged the causal predictor anchors and ordered relation pairs from the frozen source. The maximum error when recomputing the tracked step objective from logged task, KD and relation values was 5.91×10⁻⁷. Current run data covers train and development only. The trig R1 path is the analytic classical implementation of the R1 fidelity relation. This run used zero physical quantum shots.

The closed bundle has 42 indexed files and 1,458,041,706 bytes, including all four AdamW/AMP checkpoints. The audit report is f67b45b381dbf2780442541616bdbe71a6252dc34f6c95cf2dfa87ca277a9277. The direct fit events are 2581907881b7d56180885412dca844fc49d51b11596606b34c4dc98e309b76e2. The archive inventory is 24da98bfa6f599d7820a41c2d50dffd8382d2c31c532c7eaaafd09780341beb8. [Audited results](../../../artifacts/wikitext2-4080-four-v1-gtx1650-fallback-r1/audited-results.json) · [Exact fit events](../../../artifacts/wikitext2-4080-four-v1-gtx1650-fallback-r1/fit-events.jsonl) · [File inventory](../../../artifacts/wikitext2-4080-four-v1-gtx1650-fallback-r1/artifact-file-index.json)
