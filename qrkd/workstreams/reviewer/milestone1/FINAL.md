# Independent Milestone 1 determination

**The GTX 1650 completed all four registered WikiText-2 fits. The sign of the quality difference changed with the seed.** At seed 104729 the trig R1 arm reduced token-weighted development NLL by 0.000066010 nats/token. At seed 104759 it increased NLL by 0.000025399. The descriptive equal-seed mean difference was −0.000020305 nats/token. Both magnitudes are smaller than the campaign's 0.02 nats/token practical resolution. Two development seeds leave repeatability and formal equivalence unresolved. [Full unmodified numerical output](gtx_final_inspector.json) · [Signed independent review](FINAL_REVIEW.json)

| GTX seed | Ordinary KD NLL | Trig R1 NLL | Ordinary KD PPL | Trig R1 PPL | Ordinary KD active s | Trig R1 active s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 104729 | 8.279727269 | 8.279661259 | 3943.11882 | 3942.85855 | 320.904 | 312.952 |
| 104759 | 8.262814044 | 8.262839443 | 3876.98878 | 3877.08725 | 319.733 | 368.058 |

Both arms used temperature 2, output-KD coefficient 0.5 and the same frozen teacher. Native trig slot 0 added a coefficient of 0.025 on the scale-1 relation. Native ordinary slot 3 used zero. All four jobs applied exactly 127 updates. Paired methods saw identical student initializations and identical training tapes with 32,812 and 32,805 owned training tokens respectively. Each scored the same 129,276 next-token targets across 32 articles. The independent reader summed document NLL numerators before dividing by total owned tokens and exponentiating. The 254 trig updates each included a positive relation term. The short window at seed 104759 step 110 contributed the same (0,1) edge twice. [Independent enrollment](fallback_enrollment.json) · [Semantic pair tape](relation_schedule.json)

The single invocation took **1,366.594 s** end to end on the GTX 1650. Per-job active times sum to 1,321.646 s. Current shared setup took 26.101 s. The registered cold total of 1,372.380 s adds 24.633 s for the historical calibration to the four job clocks and current setup. The observed process reused this calibration. The trig/KD active-time ratio was 0.9752 for seed 104729 and 1.1511 for 104759. The timing comparison supports describing these four runs. The isolated CPU feature-kernel timing has a different scope. [Terminal accounting](gtx_final_inspector.json) · [Representation review](READINESS.md)

The returned RTX 4080 workstream remains at **0/4 fits**. Its host had an RTX 4070 Laptop GPU and exited before calibration. The hardware-specific NLL effects and training time remain unmeasured on that host. [Verified external partial return](partial.json)

Independent reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0`. Pre-outcome inspector `182310492decf08fe38eb31560dacfbcc0d5cc3e`. 8,845 bytes of unchanged UTF-8/LF inspector output have SHA-256 `b63e02a3c30e5bd5700b13a44e7adafada9e2b525e84e9f7c47440158e9ab958`. All four checkpoint and endpoint-seal fingerprints are bound in the signed review. [Replay command](FALLBACK.md)
