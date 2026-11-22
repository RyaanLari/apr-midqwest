# THEORY-001 · B05 · matching relations and predicting outputs

**2026-11-22 UTC.** Both manuscript versions infer that matching the teacher's and student's respective pairwise similarities controls their feature and prediction differences on the same input. A two-point counterexample refutes that inference under the stated assumptions. The proof also identifies what a matched matrix does determine. [Equation-by-equation audit](../theory001/AUDIT.md)

## Result and scope

Take teacher features e₀,e₁ and student features e₁,e₀. Use identity amplitude encoding on this two-point support. The map is injective and exactly preserves the finite-set distances. Each model has the identity fidelity Gram, so every reported kind of within-model fidelity discrepancy vanishes. Yet the two corresponding teacher–student fidelities are both 0. Feature MSE is 2 and the common 1-Lipschitz readout g(h)=h₀ has output MSE 1. This holds even with equal weights on the two observed points as the entire population.

The affected quantum steps are S01 10⇒11⇒12 and S02 11⇒12⇒13. The classical distance argument in Eqs. 4–6 of both sources also leaves an isometry undetermined. A 90° rotation of four centered unit vectors preserves every distance and angle and has feature MSE 2. A different failure occurs when empirical pointwise outputs already agree but unseen input mass behaves differently. With half of the population on one unseen input, the second fixture obtains empirical MSE 0 and population MSE 1/2. The revised source is the identified indexed OpenReview text. [Frozen source conditions](../theory001/SOURCE.md)

Full Gram equality determines a linear isometry between the sampled spans of the appropriate kernel feature vectors. For squared pure-state fidelity those vectors are projectors. The proof gives a perturbation bound on their linear combinations and a counterexample to always inferring a physical unitary on the statevectors. With fixed shared anchors spanning the relevant space, an inverse-stability constant and a common Lipschitz readout, a feature-to-output bound can be justified. Direct pointwise state fidelity also gives a valid observable bound. The proof treats projection error, Huber versus squared residuals, reduced observables, sampled edges and population coverage separately.

| Additional executed fixture | Measured result |
| --- | --- |
| Three pure projectors and conjugates | Equal fidelity matrices, cyclic traces (1+i)/4 and (1−i)/4. |
| Orthogonal teacher, collapsed student | All-pair squared error 2. Diagonal-only squared error 0. |
| Same features with opposite individually Lipschitz heads | Output MSE 4. |
| Direct cross fidelity and trace distance | F=9/25, D=4/5, consistent with D²=1−F. |
| Kernel approximation on both sides | Errors of 1/16 each can enlarge the projected residual 1/8 to 1/4, attaining the triangle bound. |

## Reproducibility and disposition

This is a proof audit with deterministic finite examples. Results were obtained from preregistered integer/rational matrices. No training system, selected data, gradients or hardware evidence was used. The audit says nothing about how often practical students take an equivalent but misaligned representation, or the empirical effectiveness of the full task-plus-KD objective. Actual code and unseen-data behavior remain outside the source-level result.

Producer is the reproduction worker delegated by the coordinator for the reviewer workstream. Base `5fa324fa2e66c237434a48a267063f3e62a89a9d`, frozen protocol `b1b32fb11032fd934059a40b6eef61dbd0bf4333`, clean proof/fixture code `07edf7e7e868ef73b15443792fed6d0fa8505f51`. No protocol deviations. One CPU thread, Python 3.11.5, approximately 0.000670 seconds fixture wall time. The process CPU timer reported 0.0 seconds at its resolution. Peak memory and native tokens were unmeasured. [Manifest](../../../research/evidence/THEORY-001-T1.json) · [Protocol](../../../research/protocols/THEORY-001-T1.json) · [Claim](../../../research/claims/THEORY-001-B05.json)

```powershell
C:\ProgramData\Anaconda3\python.exe -B -X utf8 workstreams/reproduction/theory001/check.py --out artifacts/THEORY-001-T1-20261122-replay
```

Use a fresh output directory. Deterministic results.json must hash to `1b9eb75e0164f7d1039578ede306f757fd87ad5c922d41cecf57c42ea038fc94`. The run.json records fresh process, commit and timing fields. The proposal is **supported B05** for the scoped positive/negative implications above, pending independent review and the coordinator’s decision.
