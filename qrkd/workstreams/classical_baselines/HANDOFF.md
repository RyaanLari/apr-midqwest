# Classical baselines handoff

2026-11-22 UTC. P1 analysis is complete as preparation. Source d63371f and the evidence await independent review. No process is active under this assignment. Protected scoring and additional scientific work are deferred per coordinator direction. [Report](reports/PROTO-001_P1_ConfirmationAnalysis.md) · [Manifest](confirmation_p1/evidence.json)

## Earlier handoffs


2026-11-22 UTC. BASE-001 B1 (C01/C02) is ready for independent review.
No process is running. The native thread is
`01a20188-578d-7c50-9e0a-8b861cdf3f46` with gpt-6.2-sol, high effort.

| Record | Identity |
| --- | --- |
| Worktree | `C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd` |
| Branch and assigned base | `agents/classical_baselines` at `1644b1c77b48f1e374f74a9108a35fba3052a716` |
| Frozen executable commit | `0a7e8967439b50a626d58200def4c23ceb4d94d7` |
| Evidence commit | The branch commit containing this handoff, the evidence index and the report |
| Raw artifact directory | `C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\base-001-b1-reference-20261122T044138Z` |
| Manifest SHA-256 | `2cf8c586cce7e87346229e4230678135dbae52d15d9a24f369d9193262d9aa6a` |
| Resolved fixture SHA-256 | `0447b8093ec5d3d1066e2970b243de13c51d8debcd1d3ebfa3cb153706f3a0ec` |

[Task report](reports/BASE-001_B1.md), [attempt record](attempts/BASE-001_B1.json),
[tracked evidence](../../research/evidence/BASE-001_B1.json) and [findings](FINDINGS.md).

Copy the unique raw artifact directory into
`C:\Users\Ryaan\Desktop\qrkd\artifacts\base-001-b1-reference-20261122T044138Z` and verify hashes against the
tracked index before accepting or retiring this checkout. The numerical checks
passed. The report records six unrelated Windows operations-test failures or
errors from the broader regression suite.

Replay at the executable commit from a checkout root with CPU PyTorch. Use a
fresh suffix for the output directory.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& 'C:\Users\Ryaan\.conda\envs\ece313\python.exe' -X utf8 tests/test_baselines.py --evidence-dir 'artifacts/base-001-b1-replay-<unique>'
```

After independent review the coordinator can integrate BASE-001 and supply
the accepted API to TRAIN-001. BASE-002 depends on the initial pilot and needs
a separate allocation and matched selection protocol. No learning-quality
question can close from these correctness fixtures.

## SPEC-002 supporting dataset packet

The complete local train/dev packet and independent evaluator check are ready.
The closed artifact directory is `C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\spec002-language-sources-20261122T045645Z`. Its manifest SHA-256 is
`a28404a9536be2cc4cee6e390dd6e7e0aac74d76a30fc01837f3cfdea21a50d1`. The source reader and cross-check ran from
`6c469699aa2d73ad3dc3661dffd6cd90c8d57e9a` against evaluator commit
`3894f503089a95ff965d90342ddb8caef4eb6ca2`.
No jobs remain. [Report and replay](language_sources/README.md) ·
[26-file hash inventory](language_sources/evidence.json)
