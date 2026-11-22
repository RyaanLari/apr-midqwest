# Model and reasoning allocation

These defaults deliberately spend stronger reasoning on mathematical claims,
ambiguous reproduction decisions and independent review. Routine implementation,
execution and reporting use faster roles. This is a proposed allocation to
calibrate on this project, not a measured benchmark of the models on QRKD.

| Native role | Model | Effort | Primary responsibility |
|---|---|---|---|
| Primary coordinator | `gpt-6.2-astra` | `high` | Plan, dispatch, integrate, adjudicate scope and resources |
| `qrkd_reproduction` | `gpt-6.2-astra` | `high` | Source versions, specification, gradients, faithful reproduction |
| `qrkd_tensor_networks` | `gpt-6.2-astra` | `xhigh` | Circuit identities, MPS bounds, exact/approximate algorithms |
| `qrkd_classical_baselines` | `gpt-6.2-sol` | `high` | Strong KD/kernel controls, surrogates and matched comparisons |
| `qrkd_quantum_extensions` | `gpt-6.2-astra` | `xhigh` | New encodings, observables, teacher-target variants, shot/noise models |
| `qrkd_experiments` | `gpt-6.2-sol` | `high` | Reproducible execution, manifests, resources and training jobs |
| `qrkd_reviewer` | `gpt-6.2-astra` | `xhigh` | Independent derivations, validation, confirmation and claim review |
| `qrkd_reporter` | `gpt-6.2-sol` | `medium` | Evidence-linked incremental and final human reports |

The primary defaults are in `.codex/config.toml`; the seven child profiles are
individual `.codex/agents/*.toml` files. Native custom roles are auto-discovered in
supported clients. Each role states its own model and effort. Do not duplicate
them in deprecated legacy registration formats. Never confuse role names with
native session IDs returned when a child is actually spawned.

## Availability and dispatch

Check the live client/account. Record requested and actual model/effort for every
thread in `state/agents.json`. If the runtime cannot override a model while
forking complete history, use a fresh child and a compact file-based task packet.
Do not use an override syntax that the actual tool does not support.

If `xhigh` is unavailable for the selected model, use its documented `high` effort
and record the downgrade. If one of the requested models is unavailable, prefer
an available current Astra-family model for scientific reasoning and an available
current Sol-family model for implementation/reporting; verify the exact supported
model ID first. If only one suitable model is available, use it, preserve role
separation and independent checks, and report the deviation. Do not silently
change provider, credentials, account billing, or permission settings.

Model downgrades are a resource decision, not evidence that a claim is weaker or
stronger. Independence comes from separate derivations, raw evidence checks and
implementations, not the model brand or two agents agreeing on the same prose.
When the reviewer is the original author of a task, assign its review to another
qualified role; the reviewer cannot independently accept its own result.

## Calibration and escalation

During the first wave compare evidence quality, correction burden, wall time and
observed token usage on several bounded tasks. Do not spend millions of tokens
running a general model tournament. Preserve the roster unless there is a concrete
failure or cost reason to change it.

Escalate a Sol implementation task to Astra/high or xhigh when it exposes an
unresolved mathematical issue, ambiguous source interpretation, or failed central
correctness checks after focused debugging. Escalate the coordinator temporarily
for a difficult synthesis only if the client supports it; ordinary dispatch does
not need maximal effort. Use the reporter at medium unless a substantive synthesis
requires a bounded higher-effort review. Do not allocate every worker the most
expensive setting simply to use the token allowance.

The requested concurrency is **seven children plus the primary**, not eight child
slots. Reserve the reporter slot. The runtime may enforce fewer slots; use the
adaptive policy in `AUTONOMY.md`. Do not purchase a different service tier to meet
the requested concurrency. Current official model/configuration sources are in
`CAPABILITIES.md`.
