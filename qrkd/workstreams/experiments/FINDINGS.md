# Experiments findings

## EXP-001 X1 — ready for independent review

The single-threaded CPU oracle passed all ten checks. A separate replay of the frozen configuration produced the same result SHA-256. The deliberately overstrict control exited 1 and retained all ten check results, including six failures. Artifact verification passed for each recorded run. The earlier replay preflight rejection survives in the evidence index and the numerical run preceding it remains preserved.

The local host exposes four physical CPU cores and one NVIDIA 4 GiB GPU in the driver inventory. The current workload used only the CPU. Framework accelerator execution and FPGA capability remain unknown.

See the [dated task report](reports/EXP-001_X1.md), [evidence index](../../research/evidence/EXP-001_X1.json) and [attempt record](attempts/EXP-001_X1.json). F01 and A04 remain open.

## SPEC-002 L1 — ready for independent review

The frozen reference shifts raw logits once, scores exactly one copy of each document target, and uses segment-specific causal attention for packed windows. Two clean CPU runs passed 13 known-answer cases and produced identical metrics bytes. The uneven-batch fixture returns four tokens, 4.852030263919617 total NLL and 3.363585661014858 perplexity. Real corpus and model adapter checks remain pending.

[Task report](reports/SPEC-002_L1.md) · [Evidence index](../../research/evidence/SPEC-002_L1.json) · [Attempt record](attempts/SPEC-002_L1.json)

## GEOM-001 G2

The 18 matched MNIST development runs used 128 updates at each of two seeds and reproduced both selected C01 base model states exactly. The 16-tuple replacement added 6 and 18 correct predictions over the base on 2,048 examples per seed. The layer, pooling, normalization and weight contrasts changed sign by seed. All eight relational settings met the authentic-bank gradient gate. Those local gradient diagnostics were not reliable predictors of the endpoint direction. [G2 report](reports/GEOM-001_G2.md) · [Machine-readable evidence](../../research/evidence/GEOM-001-G2.json)

## SHOT-001 S1

The simulated first-wire HS estimator cleared the frozen pair and batch resolution gates at 65,536 shots per setting on MNIST and 16,384 on WikiText-2. Both passed independent random audit draws on the two validation checkpoints and a disjoint late tape. R2 return-test fidelity missed the per-pair gate through 65,536 shots in both domains, despite at most 0.90% relative batch-gradient RMS error at that budget. The learning effect of those estimation errors remains an open downstream test. [Task report](reports/SHOT-001_S1.md) · [Evidence](../../research/evidence/SHOT-001-S1.json)

## SHOT-002 T1

There were 148 real fits and 14,624 student optimizer updates on matched development tapes. The joint uncertainty interval met the registered ±1-point margin for MNIST at 16,384 and 262,144 simulated shots per setting. All five tested compact WikiText-2 levels met ±.02 nats/token across three paired seeds. The ordinary KD comparison remained unresolved for the exact MNIST relation and the compact WikiText-2 exact relation slightly increased NLL. The simultaneous results establish tolerance relative to the exact relation at named training doses. Physical shots were zero. [Producer report](reports/SHOT-002_T1.md) · [Evidence](../../research/evidence/SHOT-002-T1.json)

## GEOM-001 WikiText-2 fit readiness

Across the two preregistered real fit-only tapes, all 96 relational cells passed their stage-specific derivative checks. The native auxiliary base and adapter had identical sampled VJPs. With the penultimate tap the direct relation path to the final block was absent as designed, while the full-vocabulary CE/KD update reached that block. The blind C01 gate found 11 of 24 terminal jobs and opened zero development outcomes. No causal WikiText-2 geometry result has been measured. [Task report](reports/GEOM-001_W2.md) · [Evidence](../../research/evidence/GEOM-001-W2-V1.json)
