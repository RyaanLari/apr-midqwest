# Starter distribution verification

Prepared 2026-11-21 (America/Chicago). Executed command timestamps are recorded in
UTC in `verification/checks.json`. **The research campaign has not been launched.**
All 30 research questions remain open; these checks validate the starter itself.

## Executed checks

| Check | Observed outcome | Evidence |
|---|---|---|
| Complete Python test suite | 42 passed: 13 campaign-state, 16 numerical, 13 operations tests | `verification/tests.txt` |
| Catalogue validation | 30 unique questions, 46 tasks, valid references and acyclic dependencies | `verification/catalogue.txt` |
| Deterministic numerical smoke | 10 of 10 passed | `verification/smoke_results.json` |
| Project configuration and seven custom role files | Valid TOML; required role fields present; documented models/efforts match | `verification/checks.json` |
| Single launch objective | 3,120 characters including `/goal`; below the documented 4,000-character limit | `prompts/START_CODEX.txt` at repository root |
| Local inventory | Python 3.12.14, Git available, codex-cli 0.172.0-alpha.2 | `verification/doctor.txt` |

The numerical checks exercise a small exact reference: Ry rotation conventions,
the declared CNOT ordering, single-repetition analytic fidelity, final-unitary
cancellation, an internal-entangler counterexample, angle-sum invariance,
finite-difference gradients, one-qubit reductions and mixed-state purity.
They are not full tensor-network verification or a learning experiment.

Operational tests create temporary Git repositories/worktrees, exercise safe
reentry and preservation of edits, record actual worker HEADs, and check the
local report viewer's fixed endpoints and rejection of unrelated files.
State tests reject unmet prerequisites, missing or inconsistent reviews,
self-review identifiers, changed or uncovered evidence, and premature question
closure; they also verify history retention and reopening order.

Independent read-only review checked the science/catalogue distinctions,
capability caveats, model/profile consistency, reporter ownership and acceptance
fixes. It independently reproduced rejection of the original state bypasses.

## What remains to be established

No production MPS backend, full QRKD training stack, published-model reproduction,
classical-baseline comparison, noise study or QPU experiment has been completed
by this distribution. These are explicitly catalogued research tasks.

Actual native model dispatch, account model availability, Goal continuation,
effective concurrency, UI reporting delivery and descendant token accounting
were not end-to-end tested by launching a campaign. The coordinator's live
preflight must verify them. Scientific acceptance still requires real independent
review; the CLI verifies evidence structure and hashes, not scientific truth.

## Reproduce the starter checks

```sh
python scripts/run_tests.py
python scripts/qrkd.py validate
python scripts/qrkd.py smoke
python scripts/qrkd.py doctor
```

The ZIP contains SHA256SUMS for its payload. It includes the hidden `.codex`
configuration and excludes Git metadata, virtual environments, caches and raw
temporary runs. The delivery archive is checked after clean extraction so that
tests do not depend on undeclared files from the preparation workspace.
