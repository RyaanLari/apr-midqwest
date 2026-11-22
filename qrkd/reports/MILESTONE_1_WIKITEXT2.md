# Milestone 1 · GPT-2 on WikiText-2

The one-block QRKD relation has an exact classical form on the tested feature map. Adding it to ordinary KD changed development loss in opposite directions across two matched seeds. The four fits ran on one **GTX 1650 Max-Q (4 GiB)** in **1,366.594 s (22 min 46.594 s)**, including shared setup, evaluation and output sealing. The run reused its earlier calibration. The external RTX 4080 preflight had completed zero fits. [Frozen baseline snapshot](../research/evidence/milestone1/baseline-v1.json) · [Milestone record](../state/MILESTONE_1.md)

## What the relation measures

For each token, the hidden vector is averaged into 32 normalized bins, then reduced to four grouped angles. For tokens `i,j`, the global fidelity is `K(i,j) = ∏q cos²((θiq − θjq)/2)`, with `q = 0,1,2,3`. The common final CNOT ladder cancels in the overlap. Changes that preserve the four grouped angles leave the score unchanged. [Representation derivation](../workstreams/tensor_networks/milestone1/REPRESENTATION.md) · [Independent check](../workstreams/reviewer/milestone1/READINESS.md)

| Fixed-feature check | Score or derivative agreement | Isolated timing |
| --- | --- | --- |
| GTX FP64, dense vs trig, 32 pooled inputs | Max score difference 3.33×10⁻¹⁶. Max signed input-gradient difference 1.39×10⁻¹⁷. Absolute tolerance 10⁻¹¹ for each. | — |
| CPU, independent check across 384 original student coordinates | Raw signed directional gradient 6.5645203×10⁻⁶ analytically and 6.5645195×10⁻⁶ by dense finite difference. | 3.021 ms dense, 1.655 ms trig for four fixed pairs plus a VJP. |

The isolated CPU timing measures the kernel and its derivative. The training wall times below include development evaluation. [Native replay timings](../workstreams/tensor_networks/milestone1/native_replay.json) · [Raw-coordinate verification](../workstreams/reviewer/milestone1/actual_pair.json)

## Four matched development fits

Both arms used temperature 2 and a KD mixture of 0.5. Ordinary KD was slot 3. Trig R1 was slot 0 and added relation weight 0.025 at scale 1. Within each seed the arms shared the frozen teacher, initial student, fit tape and development targets. Each run scored **129,276 next-token targets** from 32 articles. Training used 32,812 owned targets at seed 104729 and 32,805 at seed 104759.

| Seed | Arm | Applied updates | Mean NLL (nats/token) | Perplexity | Fit wall, incl. eval (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 104729 | Ordinary KD | 127 | 8.279727269 | 3943.119 | 320.904 |
| 104729 | KD + trig R1 | 127 | 8.279661259 | 3942.859 | 312.952 |
| 104759 | Ordinary KD | 127 | 8.262814044 | 3876.989 | 319.733 |
| 104759 | KD + trig R1 | 127 | 8.262839443 | 3877.087 | 368.058 |

NLL divides summed loss by the owned-token count, and perplexity is its exponential. **Trig R1 minus KD** was **−0.000066009889** and **+0.000025399121 nats/token**, respectively. Both effects are small at this dose. Two development seeds provide insufficient evidence for a stable benefit, practical equivalence or protected performance. The run applied 508 updates in total. [Independent final audit](../workstreams/reviewer/milestone1/FINAL_REVIEW.json) · [Independent numerical output](../workstreams/reviewer/milestone1/gtx_final_inspector.json) · [Compact bundle in private exchange](https://github.com/RyaanLari/qrkd/blob/b9e87ea39d55bc9d2add13db92696b0fa1c79105/handoff/wiki4080/fallback/compact-results.zip) · [Independent peer recomputation in private exchange](https://github.com/RyaanLari/qrkd/blob/d2383c578dd35b99af8b0393461b858cab0830ac/handoff/wiki4080/peer/CROSSCHECK.json)

## Replay

From the repository root, set `$gpuRun` to the retained GTX run directory and verify the four reviewed endpoints against the pinned native runner.

```powershell
python -B -X utf8 workstreams/reviewer/milestone1/inspect_fallback.py $gpuRun --source de70cf1dd6c0f57ef59455a8eefe5c493c5d722e
```

[Replay inputs and fit identities](../workstreams/reviewer/milestone1/FALLBACK.md) · [Decision options and handoff](../state/MILESTONE_1.md)
