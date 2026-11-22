# THEORY-001 corroboration for the formal reviewer

I committed the independent derivation and verifier at `0dc4390767561c16ea2c235b0e4d27c45f9d88b6` before reading the reproduction worker’s submission at `002ad0a8696bd8934e707be9020c145df14d7e3d`. The record includes all verifier outputs as exact rationals and identifies the clean executing commit. [Derivation](proof.md) · [Verifier](verify.py) · [Run record](run.json)

## Comparison with the producer

- **Finite-population readout failure.** The producer swaps two orthogonal codewords with an exactly distance-preserving amplitude encoder and obtains output MSE 1. Our centered, unit-norm square uses one fixed physical measurement on both sides and gives probability MSE 1/2. All four examples comprise the entire population, and both within-model Gram matrices agree. Thus the failure already occurs before introducing unobserved inputs, different heads or approximate matching. The encoder for our square is a similarity in Hilbert–Schmidt distance on its specified domain. The producer independently supplies an unscaled finite isometry and a literal last-wire staircase example.
- **Positive theorem.** Both derivations recover an isometry of the spans of the finite indexed density features and the same operator-norm stability bound for linear combinations. Shared-frame anchors with a positive lower frame bound can control paired features. For linear functionals on density features, agreement on every observed example is equivalent to the student functional composed with the isometry agreeing with the teacher functional on the generated teacher span. The producer additionally gives bounds from direct cross fidelity and a sufficient coverage condition for a population claim.
- **Physical interpretation.** The producer’s conjugate triples exclude a common unitary. Our two ket Gram matrices exclude both unitary and antiunitary transport because their real cyclic traces have opposite signs. This strengthens the example supporting the same span-level conclusion.
- **Partial information.** The producer’s collapse example has a full-pair error despite zero diagonal error. Our three-point example preserves a connected path of off-diagonal relations while the unobserved edge changes from 49/50 to 1/2. Our two-qubit product states match at each first-qubit reduction while their global off-diagonal fidelity changes from 1/2 to 0. This concerns subsystem projection. The separate random-amplitude projection argument in Appendix F uses a fidelity-error premise for each side.

The agreement concerns S01 §2.2 Eqs. 4–6 and §3 Eqs. 10–12, and S02 §2.2 Eqs. 4–6 and §3 Eqs. 11–13. The source for S02 is the indexed revision with the provenance limits recorded in SRC-001. These deterministic checks concern the written relation-to-output inference. They supply no measurement of a trained model, and the combined loss can add output supervision. The formal review and the campaign decision remain with their assigned owners. At the producer commit consult `workstreams/reproduction/theory001/AUDIT.md`, `workstreams/reproduction/theory001/SOURCE.md` and `research/evidence/THEORY-001-T1.json`.

Replay from the repository root:

```powershell
C:\ProgramData\Anaconda3\python.exe -B -X utf8 workstreams/quantum_extensions/theory001_check/verify.py
```
