# WikiText-2 observed matched-dose frontiers

**Warm ordinary KD was the only nondominated warm suffix.** It finished with lower development NLL, lower observed training time and lower allocated and reserved peaks than the λ=4 sparse R1 suffix from the same saved state. In the cold five-arm panel, the nondominated points were **COVER, weak sparse R1 and ordinary KD**. Their quality and elapsed-training tradeoffs are observed at the same training dose. The recorded runs contain no common-clock panel of scored checkpoints. [Executable coordinates and Pareto sets](result.json)

## Cold start · 127 updates and 32,976 fit targets

All six arms share seed 209837, the original initialization and fitting tape, the pinned GPT-2 teacher, and one terminal development evaluation on 118,080 owned targets in 28 articles. The executable verifies matching article IDs, counts, ownership keys and evaluator modes. It recomputes NLL from original sums. Macro NLL gives every article equal weight. The fixed-26 sensitivity removes row3141 and row3266 and retains 115,741 targets. [Analysis protocol](PROTOCOL.md)

| Cold arm | Token-weighted NLL | Macro NLL | Fixed-26 token-weighted NLL | Signed common update s | Inner update s | Training allocator peak MiB allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COVER R1 λ=4 | 8.297335 | 8.308433 | 8.298458 | 43.174 | 43.104 | 1,024.44 / 1,116 |
| Sparse R1 λ=.025 | 8.274465 | 8.285172 | 8.275623 | 43.727 | Unmeasured | Unmeasured |
| Sparse R1 λ=4 | 8.330084 | 8.341741 | 8.331150 | 43.871 | Unmeasured | Unmeasured |
| Ordinary KD | 8.274452 | 8.285159 | 8.275611 | 44.312 | Unmeasured | Unmeasured |
| Causal MiniLM | 8.309020 | 8.319503 | 8.310186 | 44.701 | 44.099 | 1,025.35 / 1,130 |
| Row-L2 R1 λ=.025 | 8.274312 | 8.284978 | 8.275478 | Unmeasured | 42.960 | 1,022.95 / 1,100 |

On the signed common timer, COVER had the lowest measured cost and ordinary KD had lower measured loss than weak sparse R1 by 0.00001265 nats. Weak sparse R1 used 0.584 fewer update seconds. The three points remain nondominated for the macro and both fixed-26 summaries. Changing only the metric does not erase the large observed penalties for strong sparse R1 and MiniLM. The weighted range across all six arms was 0.05577 nats. Row-L2, ordinary KD and weak sparse R1 spanned 0.0001531, all well below the 0.02 practical scale. COVER's 0.02288 nats higher loss than ordinary is just outside that scale. The small observed differences do not establish equivalence or a method winner.

Row-L2 used a different instrumented synchronized update boundary, so its time was unavailable for the primary five-arm frontier. It had both lowest time and lowest NLL in the three-arm inner-timer sensitivity. The time margin over COVER was only 0.144 s. Omitting the first recorded step timer reverses that cost order and adds COVER to that narrower frontier. In the observed allocator subset of the same three arms, row-L2 is the sole nondominated point for either peak or both and for each quality summary. The three original LU1 arms lack common per-update allocator readings. Peaks are absolute PyTorch training allocator readings that include baseline allocations. They do not measure total device residency or memory caused solely by the relation objective. [Coordinates, missing-axis checks and frontiers](result.json)

## Warm continuation · 127 more updates from one ordinary checkpoint

Each arm reused the same step-127 student, optimizer, scaler and RNG and fitted the same 32,779 new targets. Both ended at 254 updates and 65,755 cumulative fit targets. The frontier uses only the matched suffix clock and allocator window. Across each measure in the table, lower is better. [Raw identity and replay checks](frontier.py)

| Warm suffix | Applied update s | Token-weighted NLL | Macro NLL | Fixed-26 token-weighted NLL | PPL | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary KD | 43.647 | 7.414049 | 7.420408 | 7.416349 | 1,659.13 | 1,024.69 / 1,124 |
| Sparse R1 λ=4 | 43.936 | 7.435053 | 7.441526 | 7.437360 | 1,694.35 | 1,025.38 / 1,198 |

The added relation was associated with +0.021005 nats in token-weighted NLL, +0.021118 macro and +0.021011 after the fixed-two removals. Exact paired dominance favored warm ordinary for all four quality summaries, both memory axes and applied wall. The archives show 0.289 s more applied time for R1. The matched-step difference median was +4.00 ms, and R1 was slower on 85 of 127 same-index steps. Removing the first one or eight timers leaves the Pareto decision unchanged. This is a single sequential paired run from one common checkpoint.

The prior ordinary prefix contributes **44.312 s** of observed useful update time once. Both suffixes add **87.583 s**, giving **131.895 useful seconds** across the three distinct training segments. Per single-branch accounting would instead attach the same prefix to each individual path, giving 87.959 s for ordinary and 88.248 s for R1. The separately measured **130.312 s warm outer process** covers both suffixes, scoring, restore and other overhead. It excludes prefix work. The arm intervals were 56.927 and 57.482 s, leaving 15.903 s shared in that outer process. The historical LU1 process does not provide a standalone outer cost for its ordinary prefix. These separate clocks should remain separate.

## Measurement boundaries and robustness

The signed five-arm cold clocks come from the existing reviewed timing packet. This work attaches their article endpoint quality and adds the later ledgers. The 343.859 supervised seconds of those four jobs include three sequential LU1 arms in one invocation and MiniLM failure/recovery. MiniLM used 95.734 outer seconds across its two invocations and 142 physical attempts, with 44.701 canonical applied seconds or 45.006 following the restored lineage. Row-L2 took 76.578 outer seconds, including 4.926 in four calibration anchors. The row-L2 GPU job overlapped the separate CPU0 warm forecast for 36.342 s. Forty row-L2 update charges began before that overlap ended. The warm suffix observer reported no competing CPU load for its CPU4-fed paired job. The archived cold runs have fixed rather than randomized ordering and partly shared host workload. [Signed time review and device identity](result.json)

The original cold elapsed-time spread was 1.527 s across five arms. MiniLM was faster than ordinary KD on 84 of 127 matched logical step clocks, yet its total was 0.389 s higher. COVER was faster on 98 of 127 and its total was 1.138 s lower. Excluding the first one or eight from each common cold timer kept the primary nondominated set. Those summaries measure within-run timing variation and coverage, with no repeated schedules, time-specific evaluation, full power integration or energy measurements. A profile, update timer and complete invocation answer different cost questions. The isolated historical GPU profile supplies none of the missing frontier axes. This analysis gives no device advantage or matched-compute quality result. Parent question F04 remains open.

Replay using Python 3.10+ and a fresh output file. The standard-library replay reads 36 immutable blobs or archive members and produced byte-identical JSON SHA-256 2b131ffcb4a8194e4e78b267de8d06ebc0447a21ccf47ad51d8dad75e677f9f1. The first source check required equality between an article total and its single-document subtotal. The original reductions differ by up to 3.64e−12 nats in that check, so the replay uses its existing absolute numerical tolerance while retaining source totals for every coordinate. No models, new scores, accelerators or datasets were used.

~~~powershell
python -s -B -X utf8 workstreams/classical_baselines/language_observed_frontier/frontier.py --output <fresh-result.json>
~~~
