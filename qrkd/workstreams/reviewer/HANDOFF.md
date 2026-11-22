# Independent reviewer handoff

The native reviewer is `01a20188-c71a-7c51-9938-ddccdca93cd0` on `agents/reviewer`, with the assigned checkout at `C:\Users\Ryaan\.codex\worktrees\qrkd-reviewer\qrkd`. Work used one CPU and no GPU. The coordinator adjudicates the recommendations. Scientific limits, exact replay commands, independent checker IDs and underlying evidence digests are in the linked reviews.

| Target | Latest recommendation | Reviewer receipt commit |
| --- | --- | --- |
| SRC-001 and A01 | [Source audit](reviews/SRC-001_S1.json) and [source question](reviews/A01_S1.json) | `fa0a64ef97b515581baf0904baa58cfe7c1ba06f` |
| BASE-001 | [Corrected portable replay](reviews/BASE-001_B1_replay2.json) | `5aaf6003512d9709a08c1a0e21c98dc13cb3ba39` |
| EXP-001 | [Instrumentation](reviews/EXP-001_X1.json) | `771a790c0e4e45baee84703df0ad8dcce9a25160` |
| TN-001, B01 and B02 | [Circuit identities](reviews/TN-001_T1.json), [angle sum](reviews/B01_T1.json), [unitary cancellation](reviews/B02_T1.json) | `38680a8a20b3298abc7e96385723ffd56eefba2e` |
| SPEC-001 and A03 | [Feature contracts](reviews/SPEC-001_S1.json), [correspondence](reviews/A03_S1.json) | `f39157d712cc699280cb2452e41f1cc40c1df3e7` |
| TN-002 | [Exact rank bounds](reviews/TN-002_T1.json) | `e02e56c7f2bf1b43cfaa02a04b84a7b073035c53` |
| SPEC-002 | [Corrected snapshot replay](reviews/SPEC-002_L1_replay2.json) | `756d7eb9f7d886f2d44edba5c5cfb027be38c3cd` |
| SRC-002 | [Three public engines and the trainer](reviews/SRC-002_P1.json) | `61186fbfeb685e1466837e21cca99040015b49b5` |
| THEORY-001 and B05 | [Proof audit](reviews/THEORY-001_T1.json), [relation implications](reviews/B05_T1.json) | `7b2275920960502b80d8d189c9a9d3eff82cfef3` |
| REF-001 | [Differentiable dense reference](reviews/REF-001_R1.json) | `dae06aaa4c2d8399e179352d3f61dca0c339f429` |
| EXT-001 | [Registration through the whole-group tie amendment](reviews/EXT-001_R1.json) | `02f5cba99f84aed0c0b65c34851365a9f97c24bd` |
| EVAL-001 | [Language and student-weight fault injection](reviews/EVAL-001_V1.json) | `0581fcb90febc5f2e9d547144b48a474c41e8d07` |
| TN-003 and B03 | [MPS validation](reviews/TN-003_M1.json), [conditional bond theorem](reviews/B03_M1.json) | `50e2c1cffe053ec050d8dbe8702261170e25083d` |
| A04 | [Segmented and CPU float64 packed GPT-2](reviews/A04_model.json) | `451a1bd6defbe0360d819823ff31a018041f7427` |
| EXT-003 | [Synthetic positives, nulls and all ridge refits](reviews/EXT-003_S1.json) | `84f8e7bf898406d0d944c9fdd72713f96d93d493` |

As of this checkpoint, TRAIN-001 and the matched TN-004 benchmark are in progress with other roles. A02 needs the actual training entry points and must preserve the two known disconnected third-party wrappers. PROTO-001 depends on TRAIN-001. Its prospective design must allow development-only replication and preserve truly unviewed, group-disjoint confirmation or freeze all overlapping candidate decisions before any such scores are opened. The coordinator has confirmed that this campaign has not accessed official test scores.
