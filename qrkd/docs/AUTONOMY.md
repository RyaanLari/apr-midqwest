# Autonomy, continuation and budgets

## Execution contract

One primary Codex chat runs a native Goal. It allocates native children, assigns
their exact Git worktrees, receives evidence, arranges independent review, merges
coherent results, updates authoritative state, and refills ready work. A separate
reporter child prepares reports while the coordinator continues dispatching.
The ordinary scripts in this repo handle experiments and files. They do not
reimplement a research harness, invoke an LLM API, or launch nested Codex clients.

Use `prompts/START_CODEX.txt` once. Its `/goal` objective is deliberately shorter
than the documented 4,000-character limit. Keep that same objective throughout
the campaign. Evolving plans belong in files; changing the objective can reset
native usage accounting. Normal `/goal pause` and `/goal resume` controls apply
where supported by the installed client. Native automatic continuation is the
mechanism that should keep the coordinator working after an ordinary turn ends.

Opening/trusting the project, signing in, and loading the included configuration
are prerequisites. Instructions cannot grant missing runtime tools or account
entitlements. Record observed Goal support, selected model/effort, custom roles,
effective allowance and actual concurrency in `state/capabilities.json`. A `doctor`
inventory alone does not verify any of those live capabilities.

## State that survives context compaction

The coordinator owns `state/campaign.json`, `state/budget.json`, `state/agents.json`,
and `state/CONTINUE.md`. Agents read the current task packet and evidence rather
than depending on inherited conversation. Record real native child IDs, worktree
paths, commits, active process IDs, experiment manifests and next steps. Before
replacing a child, preserve its handoff. Never invent an ID or assume a new child
can see a predecessor's private conversation.

Only the coordinator writes live acceptance state. Workers write their own
branches and workstream records. Before redispatching a role, inspect its tree,
commit any useful coherent work, and synchronize the required accepted commits
into its clean branch. Never reset a dirty tree to refresh it. Explicitly pass
the new base commit and allowed paths. A worktree is filesystem isolation, not a
separate permission boundary.

Workers that finish submit evidence and yield. The coordinator resumes them with
new packets or closes/replaces them when needed. The reporter also yields between
events; it does not poll with an LLM every few seconds. Native waits and completion
events are preferable to repeatedly asking agents whether they have finished.

## Bounded work that scales

The 46 parent tasks define scientific deliverables, not 46 single prompts. The
coordinator may register grid shards, implementation subtasks, counterexample
searches, independent derivations and replications under those parents. Store each
attempt under `workstreams/<role>/attempts/<attempt-id>.json` with parent/task IDs,
protocol, inputs, resource allocation, output paths and final status. Do not change
the frozen catalogue merely to record attempts.

Task catalogue token/time values are planning limits for one attempt. They are
not native per-child enforcement and not lifetime caps on a research question.
Stop or checkpoint at an attempt boundary; authorize another bounded attempt
only when the evidence and remaining resources justify it. Set up a small
discovery wave first (up to 5M observed tokens if reliable accounting exists),
then reassess about every six accepted tasks. Avoid an enormous speculative grid
before correctness, gradient liveness and baselines are established.

When the runtime grants fewer than seven child slots, keep one for reporting when
possible and rotate ready scientific roles through the rest. With a single child
slot, alternate reporter and workers, preserving the same reporter handoff; true
simultaneous reporting/research is then unavailable. Lack of simultaneous slots
must not be described as seven active chats. CPU/GPU job concurrency is allocated
separately from chat concurrency. With one GPU, experiment launches have one owner.

## Token accounting

The project requests `goals.max_goal_token_budget = 1000000000`. This establishes
the documented native allowance for a newly created Goal, subject to live client
configuration. It does not create quota or demonstrate that descendant usage is
included. Observe the actual Goal allowance after creation.

Maintain all three concepts separately:

| Quantity | Meaning |
|---|---|
| Native Goal allowance/usage | What the installed Goal runtime actually reports and enforces |
| Aggregate campaign usage | Deduplicated coordinator + worker + reporter usage, only when available |
| Account quota/credits | Provider limits shared with other activity; may reset or exhaust separately |

For every usage observation, record timestamp, counter source, scope, whether it
is cumulative or incremental, parent/child coverage, and relevant thread/run IDs.
Never add child counters to a parent counter that already includes them. Unknown
means `null`, not zero. If aggregate accounting is unavailable, the report must say
the hard campaign-wide cap is unverified. Report known counters separately; do not
present a made-up remaining balance.

Reserve approximately 20% of a known remaining allocation for independent
confirmation and 2% for synthesis/checkpoints, adjusting the work plan rather
than postponing all review to the end. The figures are planning policies, not
promises of enforcement. Use account/runtime exhaustion signals honestly. Do not
buy credits, reset a Goal to evade its allowance, or switch to a paid fallback.
The user can adjust the intended limit in config before creating the Goal.

## Permissions and compute

The user authorizes ordinary project edits, local Git/worktrees, source research,
local dependency installation, mathematical analysis and available local compute.
Keep the actual sandbox and approval settings. The starter deliberately does not
disable them. If an approval blocks an action, consolidate the concrete blocked
items and continue useful independent work. Do not invent a workaround that
bypasses controls or repeatedly request the same access.

Paid cloud GPU and QPU allocations are initially zero. Inventory what already
exists before assuming a GPU or device. Do not buy hardware time because there is
a large LLM token allowance. Start CPU proofs, numerical oracles, tiny training,
feature-bank screening, implementation reviews and conditional resource estimates.
Larger runs remain explicitly blocked if no authorized resources exist.

Long-running numerical jobs must have recorded process/scheduler IDs, logs,
checkpoints and an observed persistence mechanism. A tool returning does not
prove its child process will survive session termination. Resume interrupted runs
from a valid checkpoint; do not silently replace them with invented metrics.

## Stop and resume semantics

| Condition | Required disposition |
|---|---|
| Every frozen question has reviewed terminal evidence | `complete`; final closure matrix and reproducible outputs |
| Verified allowance or actual account quota exhausted | `budget_exhausted`; checkpoint and open-question list |
| All remaining work blocked by concrete access/resources | `blocked`; partial conclusions and minimum requirements to continue |
| User pauses/stops | `paused` or `stopped`; preserve state and running-job inventory |
| Context compaction, completed wave, completed worker | Continue from files; these are not campaign completion |

An `inconclusive` answer requires the specified informative protocol to have been
run at declared resolution. Missing hardware/code is `blocked`. Do not expand the
core scope indefinitely to consume the allowance. Conversely, do not stop after
scaffolding or one successful experiment while ready questions remain.

Before any stop, commit coherent useful work; preserve unfinished changes; write
the exact current commit, branch, active jobs, native IDs, outstanding reviews and
next commands in `state/CONTINUE.md`; request a final reporter synthesis. If the
runtime itself stops abruptly, reconstruct these from existing logs and manifests
on resume. Resume the same chat/Goal when supported. A prompt cannot guarantee
automatic recovery from a closed app, expired environment, missing approval or
account outage; such a pause can require a user resume action, but not a new set
of manually managed worker chats.

Official capability references and verification limits are in `CAPABILITIES.md`.
