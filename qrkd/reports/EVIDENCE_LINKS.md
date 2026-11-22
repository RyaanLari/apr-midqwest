# Evidence links for GitHub readers

22 November 2026 · Links-only correction

Some archived updates point to absolute Windows paths that GitHub cannot open. The [fifth-wave reading copy](WAVE_05.md) uses repository-relative links. The archived [U0026 report](updates/U0026_fifth_wave_and_shot_training.md) remains at commit `3980931bedbc979d6f9d76f1eff97c5fb4a45c20`. Its text, table and scientific conclusions are unchanged. The map below supplies direct evidence links for earlier waves and milestones.

| Report | Tracked evidence |
| --- | --- |
| [R0 launch](milestones/00_LAUNCH.md) | [Bootstrap receipt](../research/evidence/bootstrap-20261121.json), [host capabilities](../state/capabilities.json), [task catalogue](../research/tasks.json) |
| [Wave 1](updates/U0005_first_wave.md) | [Source-version audit](../research/specifications/source_audit/SRC-001-S1.md), [classical baseline replay](../workstreams/reviewer/reviews/BASE-001_B1_replay2.json), [feature alignment review](../workstreams/reviewer/reviews/SPEC-001_S1.json), [conditional rank proof review](../workstreams/reviewer/reviews/TN-002_T1.json) |
| [Wave 2](updates/U0008_second_wave.md) / [R1 specification and gradients](milestones/01_SPECIFICATION_AND_GRADIENTS.md) | [Dense derivatives](../workstreams/reviewer/reviews/REF-001_R1.json), [evaluator review](../workstreams/reviewer/reviews/EVAL-001_V1.json), [extension comparison rules](../workstreams/reviewer/reviews/EXT-001_R1.json), [corrected GPT-2 replay](../workstreams/reviewer/eval001_g2/ASSESSMENT.md) |
| [Wave 3](updates/U0013_third_wave.md) / [R2 classical tractability](milestones/02_CLASSICAL_TRACTABILITY.md) | [Exact MPS review](../workstreams/reviewer/reviews/TN-003_M1.json), [matched CPU timing figure](../workstreams/tensor_networks/tn004/width_curves.png), [timing review](../workstreams/reviewer/reviews/TN-004_B1.json), [feature-bank evidence](../research/evidence/BANK-001-B1.json), [custody checks](../research/evidence/PROTO-001-G2-index.json) |
| [Wave 4](updates/U0018_fourth_wave.md) | [Step-cost review](../workstreams/reviewer/reviews/COST-001_C1.json), [extension screen](../workstreams/reviewer/ext002/ASSESSMENT.md), [cached-target feasibility](../workstreams/reviewer/ext005/ASSESSMENT.md), [supervisor replay](../workstreams/reviewer/reviews/EXP-001_X3.json) |
| [Wave 5](WAVE_05.md) | [Shot-training figure](../research/evidence/shot002-analysis/training-quality.png), [underlying outcomes](../research/evidence/shot002-analysis/summary.json), [independent review](../workstreams/reproduction/reports/SHOT-002_review_R1_20261122.md), [F02 decision receipt](../workstreams/reproduction/shot002_review/F02-REVIEW.json) |

Full raw SHOT-002 trial payloads remain local under `artifacts/shot002-t1-mnist` and `artifacts/shot002-t1-wikitext` in the canonical checkout. Their relative locations, sizes and SHA-256 fingerprints are recorded in the tracked inventories. The three promoted analysis files are byte copies of the retained analysis outputs. [MNIST inventory](../research/evidence/retained/shot002-t1-mnist.json) · [WikiText-2 inventory](../research/evidence/retained/shot002-t1-wikitext.json) · [Analysis inventory](../research/evidence/retained/shot002-t1-analysis.json)

Some other archived receipts still name local-only models and datasets. Use the cited tracked evidence or hash inventory to identify those files. The repository stores derived reports, evidence indices and selected analysis outputs.
