# TN-005 handoff

Ready for independent review, with no active jobs. Executable ref
`8c7be4e2c21c134bf670b5d34bf6305a6e4d39be`, clean at execution. Review packet
[report](../reports/TN-005_TM1.md), [evidence](../../../research/evidence/TN-005-TM1.json) and
[attempt](../attempts/TN-005_TM1.json). The numerical passing artifact at
`C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\tn005-schmidt-20261122T053846Z` and the fixture-setup failure at
`C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\tn005-schmidt-20261122T053754Z` are closed to writes. The retained index contains both
SHA-256s. Replay using a unique output directory and the commands in the report.

The exact fallback is shape-only. Approximate execution is first-order CPU
float64 with cutoff and QR guards. The eight synthetic cases and nine targeted
regressions passed. A separate investigator has run a direct S02 small-value,
large-gradient counterexample on the frozen backend. Feature-bank work awaits
a distinct assigned task and the required acceptance.
