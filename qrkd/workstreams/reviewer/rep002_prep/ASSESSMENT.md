# Independent prospective review of the REP-002 language panel

The registered queue contains 165 three-epoch fits across 11 losses, three corpora and five paired initializations. I reconstructed the 15 token-window orders from the six released train/development source files and the pinned GPT-2 tokenizer. All schedule hashes matched. Summing whole optimizer attempts gives 2,971,045, while multiplying actual owned targets gives 1,681,614,660. At four windows per update, the three corpus-specific per-student doses are 3,730, 30,816 and 19,473 attempts for WikiText-2, PTB and IMDb.

| Corpus | Unique train / development targets per epoch | Physical train / development targets |
|---|---:|---:|
| WikiText-2 | 2,392,474 / 247,356 | 2,392,474 / 247,356 |
| PTB | 1,077,495 / 84,788 | 1,090,586 / 84,945 |
| IMDb | 6,721,635 / 20,976 | 6,741,191 / 20,976 |

The primary denominator counts each distinct canonical text once. The physical diagnostic preserves aliases and their token multiplicities. Corpus-specific train and development source components were disjoint. I integrated the four-degree-of-freedom Student density independently and obtained 6.569700477595681 for 18 Bonferroni-adjusted two-sided intervals. Synthetic benefit, sign reversal, boundary equality, seed spread and malformed panels exercised the producer's actual analysis. Equality at 0.02 nats/token is unresolved. Empty, duplicate and inconsistent target panels failed validation.

The protocol distinguishes the one-block arXiv fidelity from the tied two-block revision and the projected observable. The original teacher adaptation, tokenizer lineage, student initialization and parts of the sampling/optimizer recipe are unidentified. Differences across source editions and use of the reserved REP fraction limit literal replication of the published whole-split results. Training projections depend on local throughput and per-step overhead. Applied updates, numerical skips and completion counts must be reported for the executed panel.

This checks a prospective reconstruction and the complete-panel requirement. The scientific parent remains open. A real protected evaluation requires terminal artifacts for every cell plus separately signed one-use custody authority. This review reads released train/development text only and grants zero scoring releases.

Replay with the project environment from the reviewer checkout.

```powershell
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/reviewer/rep002_prep/verify.py C:/Users/Ryaan/Desktop/qrkd 3fad64f1b7864aff42cd6fd86c1efbc7f5ac8f15
```
