# WikiText-2 confirmation across 11 paired student seeds

The row-L2/R1 candidate changed mean NLL by **+0.000152412 nats per target** relative to ordinary KD (95% paired t interval **[-0.000066369, +0.000371193]**). The interval includes zero. Lower NLL favors the candidate. Each seed contributes one difference over the same 118,080 owned prediction targets on 28 articles.

The between-seed SD was 0.000325660 nats and the SE was 0.000098190. The interval half-width was 0.000218781. The candidate had lower NLL in 4 pairs, higher NLL in 7 and an exact tie in 0.

| Registered magnitude | Decision from the primary interval |
|---|---|
| Original paper, 0.001329244 nats | excludes a benefit this large |
| Revised paper context, 0.002967665 nats | excludes a benefit this large |
| Standing practical threshold, 0.020000000 nats | excludes a benefit this large |

The paired geometric PPL ratio (candidate/KD) was 1.000152423, equivalent to +0.01524%.

| Article set | Owned targets per student | Ordinary KD NLL | Candidate NLL | Difference | Geometric seed PPL, KD / candidate |
|---|---:|---:|---:|---:|---:|
| All 28 | 118,080 | 8.243604474 | 8.243756886 | +0.000152412 | 3803.224 / 3803.804 |
| Fixed 26 | 115,741 | 8.245224811 | 8.245377050 | +0.000152239 | 3809.392 / 3809.972 |

Omitting each article in turn from the 28 gave means from +0.000148928 (wikitext2:dev:row3348) to +0.000161175 (wikitext2:dev:row2723).
Omitting each article in turn from the fixed 26 gave means from +0.000148672 (wikitext2:dev:row3348) to +0.000161180 (wikitext2:dev:row2723).

## Compute and scope

The first Job used 1623.171 seconds for 2,571 optimizer attempts, including the 31 saved updates of the final ordinary-KD arm. The recovery Job used 130.781 seconds for 223 further attempts. These two Jobs used 1753.952 seconds once in the physical ledger. The accepted scientific dose was 2,794 optimizer updates, 725,472 fitting target presentations and 2,597,760 scored targets across 22 endpoints. Each original target entered once per endpoint.

The result is conditional on the frozen 127-update training tape, the stated student/teacher, λ=.025, the row-L2 encoder and the 28 released WikiText-2 validation articles. The 11 seeded pairs quantify initialization/stochastic variability under these conditions. The 8 pilot pairs were analyzed separately. The original kernel choice had earlier development exposure. An effect estimate here concerns this classical implementation and this schedule.

Machine-readable source hashes, exact per-seed numerator fractions, every omission and the reviewed inference are in [CONFIRMATION-TABLES.json](CONFIRMATION-TABLES.json), SHA256 `18dfc1297c54eb40863677104b1a455d7a7a5a2cda65682faaaff34d3205f127`. [Replay authorities and received objects](CONFIRMATION-INPUT.json) · [Analysis source](combined.py)
