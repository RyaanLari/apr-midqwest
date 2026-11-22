# Protocol versioning

Create one immutable JSON or YAML protocol per comparison family. A protocol
must identify its question IDs, method/source versions, mathematical quantity,
inputs, exact pair semantics, reference implementation, precision, tolerances,
metrics, resource bounds, replication/selection rules, and analysis commands.

Numerical equivalence protocols also state whether they compare values,
gradients, optimizer updates, or training outcomes. Passing one does not imply
passing the others.

Learning protocols state development/confirmation data boundaries, effective
loss coefficients, baseline tuning allowances, initialization/data-order
pairing, practical-effect threshold, and the treatment of failed/censored runs.

The independent reviewer approves a confirmation protocol before outcomes are
observed. Changes produce a new protocol ID and explain the reason. The old
protocol and its results remain part of the evidence.

The starter intentionally supplies requirements rather than invented universal
numeric tolerances, power calculations, or hardware prices. Set these from the
actual runtime, pilot variance, and available resources, then freeze them.
