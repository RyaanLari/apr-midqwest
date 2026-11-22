# U0014 · Measured training-step costs and conditional shot counts

Recorded 2026-11-22 in America/Chicago. COST-001 is accepted and F01 is supported for the recorded 16-image MNIST step and its modeled circuit schedules. The measured CPU work, archived CUDA timing, and conditional physical workloads describe different quantities. The physical device measurements needed for F05 remain blocked under the zero-shot allocation. [F01 review](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/reviews/F01_C1.json>) · [Generated status](../STATUS.md)

## Measured local training

The registered batch had four image groups, eight ordered quantum relation occurrences, six nonself occurrences, five distinct unordered nonself pairs, and two diagonals. A step without reuse executed one student forward, one frozen teacher forward, one student backward pass, and one optimizer update. Across six CPU checks the independent reviewer counted six student forwards and six Adam updates but only three teacher forwards. Warm execution reused **28,320 logical bytes** of detached teacher data and reproduced the uncached student checkpoint bit for bit. A changed pixel, input order, or teacher identity invalidated the lookup. [Independent native step check](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/checks/cost001_results.json>) · [Recorded step and cache scope](</C:/Users/Ryaan/Desktop/qrkd/workstreams/classical_baselines/reports/COST-001_C1.md>)

The recorded dense cold-cache step took **38.43 ms**. The median of three warm steps was **28.72 ms**, including one warm observation above **115 ms**. The reviewer also reconciled **14** archived steps across the primary CPU, resumed CPU, and CUDA runs. This small trace verifies work performed and reuse behavior. Its wall times do not determine a robust cache speedup or a universal backend ranking. Systemwide transfer, implicit synchronization, and energy were unmeasured. [Whole-step ledger](</C:/Users/Ryaan/Desktop/qrkd/artifacts/cost001-train-ledger-20261122T060110Z/ledger.json>) · [Independent review](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/reports/COST-001_C1.md>)

## Modeled circuits and shots

The hypothetical full-overlap schedule uses a signed shift for every reused gate occurrence on both student endpoints. On the observed training draw, exploiting symmetry reduces six nonself occurrences to five kernel evaluations. The known full-fidelity diagonal contributes no shots or derivative. The projected D1 schedule uses three measurement bases and separate residual and shifted student blocks. The independent check verified **80 conditional scenarios**. The settings below include a cold teacher materialization and one student forward-plus-gradient calculation, at a uniform **64 shots per setting**. [Frozen cost protocol](</C:/Users/Ryaan/Desktop/qrkd/research/protocols/COST-001-v1.md>) · [Independent schedule outputs](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/checks/cost001_results.json>)

| Conditional schedule | Student settings | Teacher settings | Cold shots |
| --- | ---: | ---: | ---: |
| Actual TRAIN draw, symmetric pair reuse | 165 | 5 | 10,880 |
| Actual TRAIN draw, independent pair occurrences | 198 | 6 | 13,056 |
| 24-row D1 global fidelity | 17,940 | 276 | 1,165,824 |
| 24-row D1 projection | 2,448 | 72 | 161,280 |

These are circuit-work counts under the stated assumptions. The useful shot level, finite-shot gradient behavior, and physical runtime remain unmeasured. A reuse projection requires the same teacher, view, rows, and measured targets. SHOT-001 and downstream training must test the accuracy needed before those counts can support a practical resource comparison. [Registered first-qualifying-shot rule](U0007_dense_and_extension_design.md#extension-proposals-and-fair-shot-comparison) · [Task catalogue](../../research/tasks.json)

## Protected image membership

The committed vision allocation uses image identities and pixel hashes only. Its manifest records **zero labels decoded, zero model calls and zero scored examples**. The eventual source-replication lane contains **4,027 MNIST** and **3,953 CIFAR-10** protected rows. The separate capped comparative development set contains **2,048 rows per dataset**. These are allocation denominators. Learning results remain pending. [Identity-only allocation manifest](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/custody/v1/vision/vision-manifest.json>) · [Comparative split audit](U0013_third_wave.md#the-comparative-teachers-need-a-fresh-split)

At canonical checkpoint `b12308e9071ebaad442ca0fdca5ee93445c48adb`, I verified four cost archive digests, both active review hashes, and the four image-ledger file digests. The replay below reproduced the schedule and archive counts. Its independent matrix derivative residual was **4.16 × 10⁻¹⁷** versus **8.33 × 10⁻¹⁷** in the retained run. Both meet the frozen **10⁻¹³** threshold. The measured probe source is `bdf8e344985f74023c4e69322b9a932cf736625c`. [Run identities and artifact hashes](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/COST-001-C1.json>)

```powershell
& '.venv/Scripts/python.exe' -s -B -X utf8 workstreams/reviewer/checks/cost001_independent.py artifacts/cost001-train-ledger-20261122T060110Z
```
