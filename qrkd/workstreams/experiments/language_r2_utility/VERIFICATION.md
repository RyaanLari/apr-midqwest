# W2-R2-D1 CPU feasibility and decision

The exact R2 transfer kernel passed its dense same-kernel value and gradient checks on CPU. The runnable pilot remains inactive because the registered fit-only diversity gate failed. The three historical state alignment cosines were 0.9923746882645519 at initialization, 0.9918123950890055 at the KD terminal and 0.991482691459115 at the R1 terminal. The median 0.9918123950890055 exceeds the ceiling of 0.95. The underlying measurements are fit-only, from the independent tensor workstream at commit 6e1b305826d86846ace31a4ba2c6a6d9de17db97, observed.json SHA-256 afa0b6ba1d8788d42be20423a1dd0fd1767b8916819058935b16bd76a46709bc.

The separate real-data CPU compatibility check used one thread, logical CPU 1 and Torch 2.7.1+cu118. It compiled the unchanged 127-update utility tape without fitting. The same native first-row forwards produced finite, nonzero full-model gradients for both terms in the first four eligible B4s. R1 used the fixed λ=4 reference and exact R2 used its unweighted transfer objective. Both preserved all native pair occurrences with a frozen teacher.

| Logical B4 | Owned fit targets | λ=4 R1 gradient L2 | Raw R2 gradient L2 |
| ---: | ---: | ---: | ---: |
| 1 | 319 | 0.512726191 | 0.973533721 |
| 2 | 256 | 1.221616617 | 2.089160214 |
| 3 | 256 | 0.193393020 | 0.269783526 |
| 4 | 256 | 0.615897501 | 0.677974386 |

The pooled gradient norms were 1.473759104 and 2.417600199. The CPU-only compatible coefficient was 0.6095958731422073. Its pooled scaled-R2-to-reference ratio was 1.000000000 and 1.000000036 after FP32 coefficient rounding. This value belongs to the CPU check and was never used for an optimizer update. CPU calibration took 8.685 s, with 30.282 s whole invocation wall.

On the first fresh calibration batch, the largest student or teacher value discrepancy between exact transfer and dense R2 was 2.22×10⁻¹⁶ in FP64 and 5.96×10⁻⁷ in FP32. Maximum signed student-input VJP differences were 1.39×10⁻¹⁷ and 7.45×10⁻⁹ respectively. The separate published tiny fixture passed full paired value and live gradient checks and five synthetic diversity boundary/negative checks. The inactive genuine gate was refused before any device or model work.

CPU validation made zero optimizer updates and zero development scores. CUDA remained uninitialized, and no GPU job was launched. Language development effects, full-fit cost and GPU coefficient remain unmeasured for R2. The cosine finding applies to the three selected fit-state measurements.

- CPU invocation receipt SHA-256 d71dd51fba946b880a920806b8bacd1e861044d3f47a5f471fcb50fcdc70c59e. [Raw CPU invocation](../../../artifacts/w2-r2-d1-cpu-dry-r1/cpu-dry.json)
- CPU parameter calibration SHA-256 5e9d4a4b2f6e5712e90d4d05e443de0b60759a7edd22d9ec3bc30efc6c37d8b6. [Raw calibration](../../../artifacts/w2-r2-d1-cpu-dry-r1/calibration.json)
- [Conditional runner and exact CPU replay](README.md)
