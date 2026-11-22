# W2-HS1-R1-PRE independent dense review

The post-CNOT single-wire Hilbert–Schmidt mean failed its fitting-only gate. Mean teacher predictive Spearman was −0.12381, versus +0.66667 for global row-L2 fidelity and +0.66667 for single-wire HS1 without the CNOTs. The gain was −0.79048 versus global and only one of six windows improved. All six weighted student gradients were finite and nonzero. The result closes this observable nomination under the registered gate.

The independent numerical oracle applies the full 16×16 Kronecker Ry unitary with wire zero as the least significant bit, then multiplies the three ascending CNOT matrices. For each wire it explicitly sums over the same eight environment states in all four reduced-density entries and evaluates `Tr(ρxρy)`. The same 32 pooled row-L2 bins, native occurrence order 01,12,01,23, mean Huber, and weight 0.025 were used. Both role-specific hidden arrays, per-row hashes and causal mask keys matched the archived first B1 of the six fixed seed-104729 fitting batches. Inputs were authenticated from `a69940bce95e3c8dee7cd549c56710431d875689`, `746cf41b54680c4d3b9e82bd2f9d8afdcd6f1d7d` and the signed teacher JS distances `7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4`.

| Precision | Max ordered score difference | Max weighted raw student derivative difference | Max signed raw score VJP difference |
|---|---:|---:|---:|
| FP32 | 2.39e−7 | 5.19e−11 | 5.59e−9 |
| FP64 | 5.56e−16 | 1.09e−19 | 8.24e−18 |

The two raw derivatives were compared across all 1,536 coordinates per student window in both precisions. The immutable producer callable regenerated the exact signed and weighted gradient hashes. Detached teacher targets had no derivative. Independent dense central differences differed by at most 6.77e−12 along the chosen genuine raw directions. Equal features, repeated occurrences, zero pooled rows and the epsilon clamp on both smooth sides passed. At exact epsilon, the observed radial derivative matched the saturated side. In the independent GHZ control the mean single-wire self-overlap is 0.5, while global self-fidelity is one. The authentic post-chain teacher diagonals ranged from 0.62791 to 0.72141 and were left unnormalized. Global fidelity was identical with and without the common CNOT chain on the replayed features. The no-CNOT HS1 rank vectors matched global fidelity for these six windows despite their different measured values.

The original CPU3 benchmark measured FP32 forward with a fresh student graph, detached teacher computation, complete normalization and pooling, and full raw student backward. Each backend received the same inputs, 30 warmups and 101 alternating timed repetitions in each scope. All reported phase p10/median/p90 and ordered-occurrence denominators reproduced from the raw samples. The median paired dense-to-closed combined wall ratios were 1.971 for the first window and 1.925 for all six windows. Closed-first and dense-first medians remained above one in both scopes. Unique non-input autograd-saved storage was 1,088 versus 2,480 bytes on the first window and 6,528 versus 14,240 bytes on six windows, closed versus dense. These are storage-hook counts for a live graph. The reported process peak covers both implementations and setup. The measurement scope is an exact kernel on one CPU core. The dense path's explicit state and partial traces scale with the amplitude count, while closed one-wire coordinates use fixed-dimensional vectors per wire.

The local oracle ran one CPU thread on logical CPU1. It loaded no model or checkpoint, generated no logits, and ran no updates or evaluation. The authenticated producer result is `e05d167130d3481db46ce9fd5ce1184234c4e0d5`. Raw independent results and bit-for-bit producer comparison are retained in `artifacts/w2-hs1-r1-dense-oracle-20261122-r1`. [Exact source and output hashes](EVIDENCE.json)

~~~powershell
& $py -s -B -X utf8 workstreams/experiments/language_local_observable_review/check.py --cpu 1 --output $freshOracle
& $py -s -B -X utf8 workstreams/experiments/language_local_observable_review/crosscheck.py --cpu 1 --oracle $retainedOracle --producer $exactProducerJson --output $freshComparison
~~~
