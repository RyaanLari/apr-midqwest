# Shared scientific and evidence interfaces

These are initial contracts. Implementations may evolve through a documented
coordinator-approved interface revision; workers must not silently fork them.

## Kernel specification versus execution backend

A kernel specification states mathematics: encoding, feature grouping, gate order,
qubit convention, repetition count, measurement, normalization, and pair semantics.
A backend states an algorithm used to evaluate that exact specification.

Required future scientific interfaces:

- `pair_values(features, pairs, kernel_spec, execution_spec)` returns values in
  the declared pair order, with dtype, estimator, and cost metadata.
- `input_vjp(features, pairs, cotangents, ...)` returns a vector-Jacobian product
  with respect to classical input features, or explicitly reports unsupported.
- `capabilities()` declares exact/approximate/sampled/noisy execution, supported
  specifications, gradient method, limits, and precision.
- A feature adapter records layer, token identities, pooling, alignment, and
  preprocessing. Equal array indices do not establish semantic correspondence.
- Torch pair indices use explicit `torch.long` tensors of shape `[P,2]`.
  Specify `dtype=np.int64` when constructing NumPy indices for Torch. The
  platform default differed between the two verified Windows environments.
- A resource record distinguishes observed runtimes, shots, device work, and
  forecasts. Comparison of different kernels is a method comparison, not a
  backend-equivalence test.

The starter's `qrkd.numerics` is a stdlib small-state reference with its own
documented helper API. It does not pretend to implement every future interface.

## Run records

Each scientific run must record:

1. Unique run ID, question/task/protocol IDs, phase, and evidence category.
2. Code commit and dirty-state/patch information.
3. Resolved config with hash; dataset, tokenizer, teacher/student IDs and versions.
4. Seed identities, numerical precision, environment/lockfile, hardware.
5. Start/end times, process or scheduler ID, completion/exit status.
6. Primary metrics, uncertainty, attempted comparisons, computational resources.
7. Artifact locations and SHA-256 hashes; exact reproduction command.
8. Deviations, failures, missing information, and explicit claim scope.

`scripts/qrkd.py smoke` demonstrates a limited run manifest. Extend the manifest
for training; do not infer missing data from the smoke format.

## State ownership

Frozen question/task catalogues: `research/questions.json`, `research/tasks.json`.
Canonical live status: `state/campaign.json`, written only by coordinator.
Worker packet, queue/handoff, and findings: `workstreams/<role>/` on its branch.
Live agent ID/path registry: `state/agents.json`, created by coordinator from real
spawn responses. No hard-coded or fabricated native thread identifiers.
Budget observations: `state/budget.json`, coordinator-owned, preserving counter scope.

Question statuses: `open`, `supported`, `negative`, `inconclusive`, `blocked`.
The three middle conclusion statuses need reviewed evidence and a bounded scope.
`inconclusive` is valid only after the specified informative protocol was run;
lack of resources or missing code is `blocked`, never a shortcut to completion.

Task statuses: `ready`, `waiting`, `running`, `review`, `accepted`, `blocked`,
`failed`, `superseded`. An accepted task can have a negative scientific result.
Dependencies require accepted tasks. Superseding a dependency requires an explicit
catalogue revision and mapping, not silent bypass of the dependency.

## Review records

A review names an independent reviewer, input code/config/artifact hashes, checks
actually run, findings, scope, and acceptance recommendation. Agreement between
two summaries is not independent verification. Use the template in
`research/templates/REVIEW.json`. Terminal CLI transitions require an actual JSON
review artifact with matching target, exact recommended outcome, distinct producer
and reviewer IDs, recorded checks, scope, and SHA-256 hashes covering the supplied
evidence. The CLI verifies those structural conditions and accepted task
prerequisites. It cannot establish that the recorded review was scientifically
independent or correct; the coordinator must inspect that evidence.

Example command after the evidence and review are integrated:

```sh
python scripts/qrkd.py task-update SRC-001 --status accepted --evidence workstreams/reproduction/reports/SRC-001_001.md --reviewer workstreams/reviewer/reviews/SRC-001_001.json --note "Version map independently checked."
```

For question closure, the review's target kind is `question`, recommended_status
is `supported`, `negative` or `inconclusive`, and at least one relevant task must
already be accepted. This structural condition does not replace the question's
full scientific closure criteria. Reopen accepted task dependents before reopening
a prerequisite; inspect affected question conclusions too. State transitions
retain prior records in `state/campaign.json` history. Commit transitions and
retain immutable review/evidence files so history remains auditable.

Run `python scripts/qrkd.py verify-reviews` from the integration checkout to
rehash the active review receipts and their cited files. Use the recorded Git
checkpoint and retained raw store when reproducing a historical decision.

## Artifact retention across worktrees

Ignored `artifacts/` content does not travel with a Git commit. Before accepting a
run, the coordinator copies its unique run directory into the canonical checkout's
`artifacts/<run-id>/` store (or registers a concrete retained external store),
verifies hashes there, and integrates a small tracked evidence manifest under
`research/evidence/`. Record exact retained locations and reproduction commands.
Workers may stage artifacts in their worktrees but must not delete the sole copy.
Do not retire/recreate a worktree holding the only raw evidence. The reporter and
reviewer read the canonical evidence manifest and actual retained files, not a
relative worker path that happens to be absent from the integration checkout.
Large artifacts can remain outside Git; their hashes, provenance and location
must remain discoverable. Avoid embedding credentials in artifact locators.
