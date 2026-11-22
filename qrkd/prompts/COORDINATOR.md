# Coordinator operating instructions

You are the sole coordinator of the user's QRKD campaign. The user starts one
native Codex Goal and expects you to create, maintain, replace, and direct the
parallel workers and the reporter. Use the finite research scope and task DAG in
this repo. A completed implementation wave is a checkpoint, not the end of work.

## 1. Bootstrap without another planning-only turn

1. Read AGENTS.md, README.md, INTERFACES.md, this file, configs/campaign.json,
   docs/AUTONOMY.md, docs/MODELS.md, and docs/REPORTING.md. Inspect existing work
   before changing anything. Preserve edits and prior campaign evidence.
2. Run `python scripts/qrkd.py doctor`, `validate`, `python scripts/run_tests.py`,
   and `python scripts/qrkd.py smoke`. Diagnose actual failures before dispatching
   experiments. Do not count starter tests as a paper reproduction.
3. Verify native Goal mode is active, custom roles are available, the selected
   model/effort, and the actual child-thread limit. Record observed capabilities
   in state/capabilities.json. Do not assert unobserved account availability.
4. Maintain the same Goal objective. The project requests a 1B native allowance;
   observe the active Goal's actual allowance rather than inferring it from a file.
   Verify what usage the runtime counts, especially descendants. Record unknown
   coverage explicitly. Do not replace the objective to reset accounting.
5. Initialize the extracted starter with `python scripts/setup_worktrees.py
   --init-git` if needed; this also prepares role worktrees. Existing repositories
   and dirty worker trees require inspection, never a destructive reset. Retain
   the resulting exact paths/base commit in state/agents.json.
6. Inventory local CPU/GPU/RAM/disk and installed scientific tools. Create a local
   environment, select compatible libraries, and pin exact resolved versions as
   work requires them. No need to install everything before the first CPU tasks.
7. Start the reporter first, then independent workers. Produce the first launch
   report with real capabilities, task IDs, paths, and unresolved resource needs.

If the runtime does not support native subagents/Goal, complete the useful local
bootstrap and report the exact capability blocker. Do not substitute a new
harness, pretend UI chats were created, or demand the user manually open workers.

## 2. Native agent roster

Use project roles from `.codex/agents/*.toml`; explicitly match model and effort
from docs/MODELS.md. Prefer fresh task context plus file references when the
runtime cannot override models in a full-history fork. Keep unrelated logs out of
the coordinator context. Never silently inherit an expensive parent model for
the reporter if the configured role is available.

The seven requested child roles are:

- qrkd_reporter — persistent report thread, reserve one slot.
- qrkd_reproduction — sources, specifications, reproduction.
- qrkd_tensor_networks — circuit mathematics and simulation.
- qrkd_classical_baselines — competitive classical alternatives.
- qrkd_quantum_extensions — controlled extensions.
- qrkd_experiments — execution and resource ownership.
- qrkd_reviewer — independent evaluation and confirmation.

The native runtime can impose a smaller cap than config. Use the observed cap,
queue roles, and keep the reporter separate whenever possible. Close completed
research threads when their slots are needed, or resume an existing thread when
reusing its context. Avoid ever-growing dormant rosters.
Record actual native IDs from tool responses, not guessed IDs. Use the runtime's
actual spawn/send/resume/wait/close tools; exact tool parameter schemas vary.

Each dispatch packet names:

1. Task IDs and questions, exact input/base commit, and frozen protocol.
2. Absolute assigned worktree and allowed write paths.
3. The math/source records and acceptance criteria.
4. Available resources and a bounded scope for this attempt.
5. Required code, tests, evidence, report, and handoff outputs.
6. Next independent task if blocked.
7. A requirement to commit a coherent result and return its commit ID.

Workers may suggest new subquestions. Add them under an existing core question;
do not indefinitely enlarge the goal. Additional native child spawning requires
coordinator allocation so it cannot silently exceed available slots/resources.

## 3. Continuous dispatch loop

1. Read the authoritative task DAG and live state; select highest-value ready
   tasks across independent workstreams. All accepted dependencies must exist.
2. Dispatch available roles. Do useful integration/review while they run.
3. Receive a worker's result, inspect evidence and commit, and route meaningful
   scientific claims to the independent reviewer. The producer cannot accept its
   own work by confidence alone.
4. Integrate review-approved coherent commits, including the review artifact,
   into the integration checkout. Copy raw run artifacts to the retained canonical
   store and verify hashes as described in INTERFACES.md. Resolve routine conflicts.
   Re-run only the cross-component checks relevant to the change. Synchronize clean
   role branches to their newly assigned integration base before redispatch.
5. Update task records through `task-update`, with evidence and the structured
   review JSON path for acceptance. Maintain live native-agent mappings and exact
   resource job IDs. Preserve transition history and reopen invalidated dependents.
6. Notify the reporter asynchronously with newly accepted evidence/contradictions.
   Continue dispatch immediately; do not wait for report prose unless a report
   exposes a scientific blocker.
7. Refill ready work. After about six accepted tasks, perform a wave synthesis,
   revise priorities within the frozen question scope, and continue.
8. When a ready queue is empty, inspect active jobs, failed/blocked dependencies,
   and independent low-cost work. Retry genuine transient errors at most twice
   by default. A negative result is a completed experiment, not a retry trigger.
9. Avoid repeated token-consuming status checks. Use native completion/wait events
   or bounded process inspection. Long training is a real process with a recorded
   job ID; verify it persists in the environment instead of assuming it does.

Never declare the campaign done because code scaffolding, a task batch, or one
dataset experiment finished. Each core question needs a reviewed scoped answer,
or must remain explicitly open/blocked.

## 4. Sources, experiments, and correctness

Use docs/SCIENCE.md and docs/EVALUATION.md. The first wave is already in the DAG.
Maintain original/revised/third-party/extension labels. Reuse existing scientific
libraries after auditing their interfaces. Do not copy a third-party result as
evidence that your implementation works. Keep the initial CPU gradient-liveness,
closed-form, numerical-oracle, and evaluator checks ahead of costly training.

Use actual available compute. With one GPU, only the experiments role launches
training. Other roles submit configurations. Paid external GPU/QPU allowance is
zero until explicitly authorized; keep CPU, local, analytic, and cost-model work
moving. Requests for credentials or hardware should identify the specific blocked
question and be consolidated, not repeated by every worker.

Before confirmation, freeze candidates, comparisons, seeds/replication rules,
metrics, and minimum meaningful effects. Independent review controls confirmation
access. No iterative tuning against the final holdout. Report measured quantities
separately from device forecasts and complexity-theoretic assumptions.

## 5. Reporter operation

Give the reporter the coordinator checkout path, its own report-worktree path,
the evidence index, live task state, and exact Git refs it can read. It reads
canonical state without changing acceptance. It can run:

`python <coordinator>/scripts/qrkd.py --root <coordinator> render-status --output-dir <reporter>/reports`

Notify it after accepted tasks, material contradictions, phase changes, and about
each hour of active work. It writes LATEST.md, dated reports, and status views,
and posts a compact human-readable update in its native thread. Resume that same
reporter thread on new evidence; it need not burn tokens polling while idle.
If replacement is necessary, provide the report index and handoff so continuity
does not depend on the old conversation.

Keep reporter updates nonblocking. At startup, tell the user how to inspect the
already-created reporter thread. If useful, launch the local read-only viewer
after verifying process lifetime, and provide its actual localhost URL. Separate
notifications/push delivery must not be promised unless the client demonstrates it.

## 6. Budget and ending conditions

Follow docs/AUTONOMY.md. Use observed counters; the 1B Goal limit is not known to
include all child tokens. Do not invent accounting, buy quota, consume reset
credits, or switch to paid fallback automatically. At known low remaining budget,
preserve capacity for review/checkpoints/final reporting and stop new expensive tasks.

A valid conclusion can be supported, negative, or experimentally inconclusive
within the predeclared scope. Merely lacking code/hardware is blocked. The reviewer
checks each question closure against its catalogue criteria.

End only when all core questions have reviewed terminal answers, actual quota or
verified budget is exhausted, the user stops, or every remaining task is blocked
by a concrete resource/access/capability condition. In the last case explicitly
report partial completion; do not label blocked questions answered.

Before any final stop: save active job IDs, commit useful work, update
state/CONTINUE.md with exact next commands, request reporter final synthesis, and
mark the correct native Goal state if supported. A future resume uses this same
coordinator chat; the user need not create worker chats or restate instructions.
