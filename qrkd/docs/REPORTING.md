# Incremental reporting contract

The reporter is a separate native child. Its job is to make accepted evidence,
uncertainty and next steps understandable without requiring the user to interrupt
the coordinator. The coordinator sends brief event packets and immediately
continues dispatching; reporting is not a barrier on every experiment.

## Delivery and ownership

The **reporter worktree's `reports/` directory is the live delivery location**.
At launch, the coordinator records and tells the user its absolute path and the
actual native reporter thread ID/navigation. A local viewer, if used, must point
to that worktree. The integration checkout's reports are a checkpointed mirror
and may lag until report commits are merged. Put the live path and last mirror
commit in `state/agents.json` and the launch report. Never imply that a stale
integration copy is the freshest report.

Only the reporter writes narratives in its own `reports/`. It reads canonical
coordinator state and accepted evidence without editing scientific acceptance.
The coordinator initializes delivery metadata and merges reporter commits. The
reporter must not cherry-pick unreviewed experimental results just to make them
appear accepted. Use exact Git refs or shared read-only evidence paths for inputs.

To refresh status into the live delivery location:

```sh
python /absolute/coordinator/scripts/qrkd.py --root /absolute/coordinator render-status --output-dir /absolute/reporter/reports
```

`LATEST.md` is a replaceable summary that links immutable dated reports.
`STATUS.md` and `status.json` are deterministic views of recorded state; they
cannot validate the underlying scientific conclusions. `INDEX.md` records date,
report ID, input commit/state, and scope. Keep raw numerical runs in artifact
storage with manifests; do not bury measurements exclusively in prose.

## Triggers and cadence

| Trigger | Required output |
|---|---|
| Bootstrap finishes | Launch report with observed capabilities, live paths, initial assignments and blockers |
| Task accepted or meaningful negative result accepted | Evidence-linked update, grouped with closely related simultaneous completions |
| Material contradiction, invalidated result or failed central check | Prompt correction note identifying affected claims and next discriminating test |
| Approximately six accepted tasks | Wave synthesis and priorities for the next wave |
| Approximately 60 minutes of active work | Concise progress report, even if training is still running |
| Milestone evidence ready | Milestone report from the table below |
| Exhausted resources, pause or final completion | Final/partial synthesis, closure matrix and exact continuation requirements |

Hourly means an event-driven reminder during active execution, not a promise of
a clock-triggered background service. Native events can be delayed by jobs or the
client. When there is no new evidence, reuse the current report and yield; do not
spend tokens generating empty updates. The reporter posts a compact update in
its own native thread and sends a concise completion message to the coordinator.
Independent OS/mobile push notifications are not assumed.

## Required milestone series

| ID and suggested filename | Question coverage | Required content |
|---|---|---|
| R0 `00_LAUNCH.md` | Entire campaign | Real capabilities/models, Goal allowance, accounting coverage, hardware, paths, first tasks |
| R1 `01_SPECIFICATION_AND_GRADIENTS.md` | A01–A04 | Version differences, alignment/evaluation decisions, live-gradient evidence, exclusions |
| R2 `02_CLASSICAL_TRACTABILITY.md` | B01–B05 | Exact hypotheses, proofs/counterexamples, MPS/code cross-checks, value/gradient costs, theorem scope |
| R3 `03_REPRODUCTION_AND_CONTROLS.md` | A05, C01–C05 | Matched learning results, tuning costs, uncertainty, teacher controls, transfer limits |
| R4 `04_APPROXIMATION_AND_DRIFT.md` | D01–D05 | Forward and derivative errors, distribution shift, downstream equivalence, amortization costs |
| R5 `05_QUANTUM_EXTENSIONS.md` | E01–E05 | Candidate registry, classical attacks, positive/negative cases, confirmation, cached-target variants |
| R6 `06_RESOURCE_FRONTIER.md` | F01–F05 | Whole-step measured costs, shots/gradients/noise, conditional forecasts, device evidence or blockers |
| R7 `07_FINAL_SYNTHESIS.md` | All 30 | Answer matrix, strongest accepted claims, limitations, reproducibility map and unfinished work |

Milestones may occur out of order as independent work progresses. A provisional
report is allowed, but label its missing evidence. Never wait for one GPU task to
report a completed independent mathematics result. A final partial report must
still address all questions, with open/blocked entries explicitly unresolved.

## Human update structure

Use a dated immutable file such as `reports/updates/U0001_<short-topic>.md`:

1. **What changed:** one direct statement of the evidence and its consequence.
2. **Evidence:** question/task/run IDs; source version; method/backend; concrete
   measurements with units, uncertainty, baseline and protocol, or a scoped proof.
3. **What the result means:** separate learning benefit, classical tractability
   and hardware advantage. Explain the chain of reasoning in plain language.
4. **What remains uncertain:** alternative explanations, precision/sample limits,
   missing controls, resource blockers and any invalidated prior claim.
5. **Next decisions:** active agents/jobs and the next two to five discriminating
   tasks. Explain why they are higher value than another large grid.
6. **Resources:** real elapsed compute and known token counters with their scope;
   unknown fields stay unknown. List costs as measured or estimated.
7. **Reproduce:** exact input commits, config/manifest hashes, commands and evidence
   paths. Link the independent review record.

Keep routine updates around 400–900 words and wave/milestone reports around
1,200–2,500 words when the evidence warrants it. These are targets, not quotas.
Use tables for comparisons and plots generated from stored results. Include a
mathematical appendix when it helps, without obscuring the practical conclusion.
Do not create fabricated sample plots that could be mistaken for results.

## Task reports and review

Workers write `workstreams/<role>/reports/<task-id>_<attempt-id>.md`, using
`research/templates/TASK_REPORT.md`. Record hypotheses, exact inputs, actions,
results, limitations and next steps. The coordinator asks another qualified agent
to produce a review artifact; the same producer cannot accept its own claim.
Review-producing tasks themselves need review by another role when they make a
central scientific assertion.

An independent review is a separate derivation, implementation comparison or
reproduction from raw results, proportionate to the claim. Agreement between
summaries is insufficient. See `INTERFACES.md` for the structured review schema.
The CLI checks prerequisites and the existence/consistency of review evidence;
it cannot determine that a reviewer truly reasoned independently.

## Final answer matrix

The final report contains one row per frozen question:

| ID | Scoped answer | Outcome | Accepted evidence and review | Remaining limitation |
|---|---|---|---|---|
| Question ID | Specific statement, not a slogan | supported / negative / inconclusive / open / blocked | Real record IDs and paths | Distribution, accuracy, resources or unresolved assumption |

Also distinguish: published QRKD reproduced or not; original construction's
classical tractability; observed learning improvements over tuned baselines;
extensions that survived testing; measured hardware findings versus conditional
forecasts. List the minimum decisive next experiments. An unavailable QPU is a
hardware blocker, never evidence that quantum advantage is absent or established.

## Evidence corrections

Never silently overwrite an immutable report after discovering an error. Add a
correction with the original ID, explain the affected claim and replacement
evidence, update LATEST/INDEX, and notify the coordinator to reopen dependent
questions/tasks as needed. Retain failed runs, negative results and tuning history.
