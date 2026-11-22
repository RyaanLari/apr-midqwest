# Independent audit of five matched-dose WikiText-2 costs

**Signed for the measured fixed-dose claims.** All five arms completed 127 scientific updates on the same ordered 32,976 fitting targets. Each scored only its final checkpoint on 118,080 targets from 28 articles. Their recorded useful-update clocks span 43.174–44.701 seconds. At the shortest observed clock, only COVER had reached a scored checkpoint. These data identify the observed costs of the five matched-dose endpoints; equal-time quality remains unmeasured. [Independent receipt](measured.json)

| Arm | Synchronized useful-update s | Terminal evaluation s | Completed updates at 43.173786 s | Owned targets at that clock |
|---|---:|---:|---:|---:|
| Sparse trig R1 λ=.025 | 43.727179 | 5.761272 | 125 | 32,464 |
| Ordinary KD | 44.311670 | 5.544098 | 123 | 31,952 |
| Sparse trig R1 λ=4 | 43.871333 | 5.569879 | 125 | 32,464 |
| Calibrated causal MiniLM | 44.700502 | 5.625799 | 122 | 31,696 |
| COVER R1 λ=4 | 43.173786 | 5.275687 | 127 | 32,976 |

I rehashed all 42 immutable Git blobs/archive members cited by producer `c77355704f6c5492ac02a7249458646059557b43`, then used independent standard-library code to read the original four invocations at `4d6b6ce6f8828a2761f732a132f95cfdee8763e4`. Decimal summation of their recorded elapsed-interval strings reproduced all 635 useful-update clocks, the component medians, 140 per-article evaluation durations and every published common-clock prefix count. Evaluation-attempt ledgers identify only step 127. The verifier projected elapsed durations from terminal receipts and made no model or score calls. [Independent reaggregation](audit.py)

### Scientific and physical recovery time

MiniLM’s released 127-step journal contains 45 original applications and 82 new recovery applications. The actual returned checkpoint descends from step 32, followed by 13 reapplications and 82 new updates. Substituting the 13 reapplication timings gives **45.006082 s** for this physical lineage. Recovery also charged a skipped step-46 presentation. Across the original and recovery invocations there were **142 physical attempts, 140 applications and 36,846 presented targets**. The 141 instrumented attempts totaled 50.864811 s. Replay of steps 33–45 used 4.707688 s and 3,358 targets. The charged AMP-skipped recovery presentation used 1.456622 s on 256 targets. Step-46 monitoring included model/optimizer fingerprints and state diagnostics in the attempt timer. The original failure’s last charge-to-native-exit interval of 0.302636 s includes failure handling; no inner update duration survived. [Recovery breakdown](measured.json)

The two MiniLM processes consumed 95.734000 supervised seconds. After separately accounting for the 141 measured physical attempts, four-anchor calibration of 1.245918 s and 5.625799 s of terminal evaluation, their combined residual is **37.997472 s**. It includes the original failed attempt, startup, restoration, checkpointing and other work; the records do not supply a disjoint allocation across those activities. The single LU1 process for three arms consumed 181.063 s and left 32.277571 s shared after all three update and validation sums. COVER consumed 67.062 s and left 18.612528 s on the same accounting. The four observed process clocks total **343.859 s** when each invocation is counted once. These are distinct from native charged ledger seconds or a per-arm allocation of shared overhead. [Process and native ledger records](measured.json)

### What the clocks and memory counters measure

The step boundaries end after GPU synchronization. They measure elapsed host time, including work by the runner, optimizer and any waiting. MiniLM and COVER also recorded inner complete-step clocks totaling 44.099271 and 43.103617 s; the native LU1 arms have no such inner samples. The three LU1 journals contain no per-update peak allocator byte counters. Across their 127 canonical samples, MiniLM recorded peak allocated/reserved memory 1,025.35/1,130 MiB and COVER 1,024.44/1,116 MiB. Across 141 instrumented MiniLM physical attempts including recovery, allocated memory reached 1,027.23 MiB. These are PyTorch device allocator high-water counters, with baseline allocations included. The failed uninstrumented attempt, total device residency, host RAM, energy, and each method's exclusively attributable allocation remain outside their coverage.

The methods ran in nonrandomized time windows on the same GPU with a CPU4 feeder and overlapping host work. The 3.54% useful-clock spread quantifies that realized schedule. Timing replicas across independent runs, controlled thermals/load and common-time quality observations would be needed for an intrinsic method speed ranking or equal-time utility claim. A faster method could idle until a slower job finishes, but that does not observe what either learner would do with an equal amount of useful work before a scored endpoint.

Scoped review by native investigator `01a20188-ec3f-7161-b572-9759c91b1095`. Independent execution commit `7bd27bd`. The canonical measured receipt has SHA-256 `764548612b1772787e73ec21e7d7d99abddf3571b4a408a0ad8ee751e37a35c9`. Replay from the role worktree with Python 3.10+ and a fresh output file.

```text
python -s -B -X utf8 workstreams/tensor_networks/language_matched_cost_review/audit.py NEW_COST_RECEIPT.json
```
