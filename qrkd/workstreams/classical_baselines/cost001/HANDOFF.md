# COST-001 handoff

Ready for independent review. The final executable commit is `bdf8e344985f74023c4e69322b9a932cf736625c`.
The [report](../reports/COST-001_C1.md) and
[hash inventory](../../../research/evidence/COST-001-C1.json)
cover the two passed CPU measurements, the accepted CPU and CUDA receipts,
and the conditional device setting/shot budgets. CPU and GPU historical run
artifacts were used read-only. The passing raw stores
`C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\cost001-train-ledger-20261122T060110Z` and
`C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\cost001-train-ledger-20261122T055717Z` are closed to writes. No jobs remain.

The resource comparison scope is an archived, frozen first MNIST training batch.
Reuse requires identical teacher and local context identity. Device shots are
counted for each separately shifted rotation occurrence. Physical runtime is
unmeasured. Review can follow the source pin and the replay commands in the
report. SHOT-001 may consume these declared setting and shot budgets once the
task prerequisites are accepted.
