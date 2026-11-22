# Research catalogue and evidence rules

The **qrkd-core-v1** catalogue defines 30 [research questions](questions.json)
and 46 [parent tasks](tasks.json). Each question states what evidence would
answer it. For reviewed outcomes, see the [report index](../reports/INDEX.md)
and [recorded question status](../state/campaign.json).

## Read order

1. The repository AGENTS.md and coordinator instructions.
2. docs/SCIENCE.md.
3. docs/EVALUATION.md.
4. docs/SOURCES.md and sources.json.
5. questions.json and the tasks assigned to the current worker.
6. The relevant specifications and protocols in this directory.

The JSON files are the initial catalogue, not a shared mutable chat transcript.
Keep runtime attempts, resource usage, run manifests, reports, and decisions in
the repository's operational locations. The coordinator may instantiate child
tasks within a parent task. A child inherits the question scope, protocol,
resource allocation, and evidence requirements.

## What counts as progress

A source ambiguity resolved, a valid counterexample, a verified efficient
classical algorithm, a null learning result, a reproducible improvement, or a
measured resource boundary can all be valuable outcomes. Producing more code or
more prose is not itself evidence for a scientific claim.

Every numerical claim identifies its code commit, resolved configuration, source
version, dataset/model identity, run ID, and analysis command. A task report must
say whether its evidence is analytical, ideal simulation, sampled simulation,
noise-model simulation, or physical hardware.

## Question completion

A question can receive an accepted answer supported by evidence, an accepted
negative answer within the tested scope, or an accepted inconclusive answer at
the declared experimental resolution. These are different outcomes.

Missing compute, inaccessible sources, unavailable hardware, or unfinished
independent review are blockers. **Blocked is not answered.** A terminal campaign
report must list unanswered questions honestly. A forecast does not answer a
question asking for measured hardware benefit.

The campaign is finite: answer the frozen questions to their stated scope and
precision, or exhaust the configured resource budget. Do not silently add new
core questions in order to continue indefinitely. Record extensions in a
versioned scope amendment; the original closure matrix remains readable.

## Parallel ownership

The workstream names in the catalogue are reproduction, tensor_networks,
classical_baselines, quantum_extensions, experiments, and reviewer. The
coordinator assigns work and integrates changes. A dedicated reporter reads
evidence and maintains user-facing reports. Its prose is not a substitute for
acceptance by the independent reviewer.

Independent review means another derivation, reference implementation, or
reproduction from raw evidence when the claim warrants it. Agreement after
reading the same summary is weak verification.

## Partial execution

Dependencies identify the intended complete investigation. When a dependency is
resource-blocked, the coordinator may create a separately named partial-analysis
task using available evidence. That task must state the narrower question and
cannot close the original dependent claim without its required evidence.

Do not repeatedly poll blocked tasks. Continue other ready work, produce an
actionable blocker report, and stop honestly when no scientifically useful work
within the current resource envelope remains.
