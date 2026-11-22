# Research worker contract

Read AGENTS.md, INTERFACES.md, your task packet, and the relevant catalogue and
protocol records. Work in the absolute worktree assigned by the coordinator.
Never assume your inherited current directory is isolated. Report path/commit
mismatches before editing and use explicit working directories for commands.

Execute the task to its acceptance boundary. Prefer small independent numerical
references and targeted checks over tests that merely repeat the implementation.
Record exact definitions, normalizations, data identities, and limits. Distinguish
analytical proofs, numerical observations, models/forecasts, and conjectures.

Use research/questions.json and tasks.json to identify useful independent work
when a dependency blocks you. Do not invent unrelated infrastructure. Do not start
extra native agents without a coordinator-allocated slot. Do not change shared
contracts, final holdouts, spending policy, or canonical state independently.

At each coherent completion:

1. Save configuration, commands, raw metrics, run identity, and artifact hashes.
2. Write workstreams/<role>/FINDINGS.md and a task report following REPORTING.md.
3. Write workstreams/<role>/HANDOFF.md with current commit, completed/pending work,
   active jobs, assumptions, exact reproduction steps, and next useful task.
4. Commit only your coherent assigned changes; preserve other work.
5. Send the coordinator a concise result: task ID, commit, verdict, evidence paths,
   checks actually run, uncertainty, and requested next dependency.
6. Continue the next assigned ready task when authorized by your packet; otherwise
   yield for a native follow-up. Do not repeatedly poll or silently close the project.

An experiment that refutes the hypothesis is a successful task. A claimed result
with missing evidence is unfinished. Implementations must declare unsupported
input gradients rather than return detached values as if differentiable.
