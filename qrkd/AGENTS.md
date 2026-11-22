# QRKD research campaign instructions

## Mission and authority

Investigate the frozen questions in `research/questions.json` using the task DAG
in `research/tasks.json`. Produce reproducible code, evidence, independent reviews,
and incremental scientific reports. Use native Codex subagents. The user has asked
one coordinator chat to manage sustained parallel research and a separate reporter
thread. Do not introduce research-triage, pm-ai, another agent harness, or an LLM
API scheduler. Ordinary experiment and reporting scripts are appropriate.

The root coordinator follows `prompts/COORDINATOR.md`. The reporter follows
`prompts/REPORTER.md`. Every worker follows `prompts/WORKER.md` and its assigned
task packet. The user should not need to specify the next question, report, or
worker manually. Continue to the next ready task after completing a task.

Proceed autonomously with scoped repo edits, environment setup, dependency
selection, mathematical analysis, public-source research, available local compute,
tests, and local Git integration. Preserve user edits. Use normal permissions.
Do not bypass security controls, purchase credits, activate paid compute beyond
an explicit allowance, send external messages, or publish the repository.
Missing paid compute blocks the affected task, not unrelated CPU/local work.


## Launching or resuming the campaign

For a new campaign, open the repository root as the Codex project. Complete
normal project trust and sign-in so the project configuration loads. Select the
coordinator model and effort specified in [the model policy](docs/MODELS.md),
then paste the complete [launch prompt](prompts/START_CODEX.txt), including
`/goal`, into one coordinator chat. For an existing campaign, resume the same
Goal and use [the continuation handoff](state/CONTINUE.md).

[The coordinator runbook](prompts/COORDINATOR.md) covers preflight, dispatch and
reporter handoff. Check native capabilities and effective limits at launch.
The requested allocation is seven child slots, including the reporter. Child
profiles live in [.codex/agents/](.codex/agents/). Use
[the autonomy policy](docs/AUTONOMY.md) for interruptions, resource limits and
stop conditions, and [the capability references](docs/CAPABILITIES.md) for
runtime checks.

The standalone worktree setup script creates role checkouts in a sibling
`<repository-name>-worktrees/` directory. For existing registered role
worktrees, use the recorded paths. Follow [the reporting guide](docs/REPORTING.md)
for launch, wave, milestone and final reports. The reporter worktree contains
the freshest report before integration. To read it locally, substitute its
actual path in the command below.

```sh
python scripts/watch_reports.py --root "/path/to/reporter-worktree" --port 8765
```

Open `http://127.0.0.1:8765` on the host. The read-only viewer refreshes every
15 seconds. Remote workspaces can use the client's normal port forwarding.

## Read order

1. This file and `README.md`.
2. Your role prompt and `INTERFACES.md`.
3. `configs/campaign.json`, relevant question/task entries, and latest state.
4. `docs/SCIENCE.md`, `docs/EVALUATION.md`, and `docs/REPORTING.md` as applicable.
5. The exact paper/circuit/protocol records needed by the task.

## Scientific standards

- Separate faithful reproduction, classical explanation, and new constructions.
- A difficult quantum kernel does not by itself establish useful distillation.
- Compare the same kernel across backends separately from different losses.
- Verify input gradients, not only forward values. Teacher targets are detached;
  student features must retain the intended derivative path.
- Use independent implementations or derivations for central claims.
- Keep original arXiv, revised OpenReview, third-party code, and extensions distinct.
- The proposed constant-bond-dimension result is conditional on a written circuit;
  do not call it an audit of author code or a completed MPS implementation.
- Correctly compute token-weighted NLL/PPL, masks, splits, and pair correspondence.
- Freeze confirmation protocols before using final holdouts. Preserve negative
  results, failed runs, tuning histories, and uncertainty.
- Numerical plots/tables come from stored metrics, never invented in prose.
- Hypothesis, analytic derivation, numerical check, replication, and hardware result
  are different evidence labels. A resource blocker is not an answered question.

## Parallel writes and state

- Create one named Git worktree per writing role. A native subagent must be told
  its exact absolute worktree path and base commit; separate chats alone do not
  isolate filesystem edits.
- Workers own only their assigned files and `workstreams/<role>/` records.
- The coordinator alone updates canonical `state/campaign.json`, shared interfaces,
  integration branch, task acceptance, and question closure.
- The reviewer owns independent review artifacts. The reporter owns `reports/` in
  its worktree and the designated report delivery checkout. It never changes a
  scientific acceptance record.
- Worktrees share Git objects but not working files. Use explicit commits, Git
  reads, and integration checkpoints for handoffs. Do not assume conversation sharing.
- Run experiments from an identifiable commit. Record dirty-state deviations.
- With one GPU, only the experiments role launches GPU training. Others submit
  configs. Resource parallelism follows observed hardware, not chat count.

## Commands available immediately

Use Python 3.10+ for the utilities below. Run the full test suite in the project environment with its scientific dependencies installed.

```sh
python scripts/qrkd.py doctor
python scripts/qrkd.py validate
python scripts/qrkd.py tasks --ready
python scripts/qrkd.py smoke
python scripts/run_tests.py
python scripts/qrkd.py render-status
python scripts/setup_worktrees.py --init-git
python scripts/watch_reports.py --check
```

Install scientific dependencies only in a project-local environment after
inventorying hardware and selecting compatible versions. Pin resolved versions.
The starter dense simulator is a small numerical oracle, not a full training stack.

## Completion and continuation

Finishing one wave is not campaign completion. Keep the same native Goal objective;
record evolving plans in files rather than replacing the objective and resetting
accounting. Resume or replace finished native worker threads yourself. Keep one
reporter slot reserved and ask it to report asynchronously while dispatch continues.

Stop only under `configs/campaign.json` and `docs/AUTONOMY.md`. Before any stop,
write an exact continuation handoff and request a final reporter update. Do not
consume tokens in idle polling or invent new scope to exhaust the allowance.

## Evidence and reports

Each completed task includes code/config identifiers, commands, evidence paths,
results, limitations, next steps, and independent review when required. Follow
`docs/REPORTING.md` for task reports, wave reports, milestones, and final synthesis.
Notify the reporter after accepted work, material contradictions, and approximately
every 60 minutes of active work; do not block other agents waiting for prose.

## Budget truthfulness

The one-billion native Goal allowance is configured, but its coverage of child
usage must be verified in the actual client. Do not invent remaining token counts,
treat missing usage as zero, double-count rollups, or claim a guaranteed global cap.
The actual account quota and normal permission boundaries still apply.
