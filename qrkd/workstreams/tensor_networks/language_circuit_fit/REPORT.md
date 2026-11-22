# CIRCUIT-LM-FIT01. Effect of a second tied circuit block on WikiText-2 fit gradients

**The R2 variant failed the prospective pilot screen.** The median cosine of its relation gradient to R1 over all 30,339,456 trainable student parameters was **0.991812**, above the maximum eligible value of **0.95**. Adding a second encoding and CNOT staircase increased the unweighted gradient magnitude about tenfold. After matching magnitudes at initialization, R2 and R1 remained within 2.0% of each other in magnitude at both terminal student states. The depth change still produced a 12.3–13.0% orthogonal component relative to the R2 norm. No pilot was queued by this study. [Pre-observation pilot rule](COORDINATOR_RULE.md) · [Raw evidence](observed.json)

| Student state, seed 104729 | Ordinary KD gradient L2 | R1 gradient L2 | R2 gradient L2 | R1/R2 full-parameter cosine | R1/R2 raw tap cosine | Signed KD/R2 cosine | Matched weighted R2 / KD L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 6.32307 | 0.069630 | 0.680322 | 0.992375 | 0.961858 | +0.013002 | 4.405% |
| Ordinary-KD terminal | 1.83693 | 0.006731 | 0.067059 | 0.991812 | 0.962202 | +0.014559 | 1.495% |
| Trig-R1 terminal | 1.83671 | 0.006798 | 0.067635 | 0.991483 | 0.961926 | +0.014414 | 1.508% |

The relation gradients in the magnitude columns are for unweighted positive mean Huber losses against detached teacher pair scores. The last column sets R1 λ to 4 and uses the R2 equivalent derived on this single initialization batch, λ = 0.40939549. For the historical R1 λ = 0.025, the equivalent R2 weight is 0.00255872 and its shares of the KD gradient norm are 0.02753%, 0.00934% and 0.00942%. Both weights scale all coordinates equally and preserve cosine. These are single-batch calibration observations, with no four-batch utility-pilot recipe inferred. The ordinary-KD gradients include both CE and temperature-2, T²-scaled KL on all 319 tokens. Signed KD/R1 cosines were +0.010106, +0.014136 and +0.013980. [All norms, signed inner products and directional derivatives](observed.json)

## The model gradient and the tap see different angles

| Parameter group | R1 / R2 L2 at initialization | R1/R2 cosine, initial | KD terminal | R1 terminal |
|---|---:|---:|---:|---:|
| Tied token embedding / LM head | 0.00907 / 0.08868 | 0.99162 | 0.99088 | 0.99058 |
| Position embedding | 0.00902 / 0.08810 | 0.99160 | 0.99075 | 0.99045 |
| Transformer block 0 | 0.04590 / 0.44918 | 0.99267 | 0.99136 | 0.99101 |
| Transformer block 1 | 0.03125 / 0.30496 | 0.99242 | 0.99162 | 0.99128 |
| Transformer block 2 | 0.02476 / 0.24159 | 0.99203 | 0.99225 | 0.99193 |
| Transformer block 3 | 0.02031 / 0.19782 | 0.99188 | 0.99262 | 0.99231 |
| Transformer block 4 | 0.01807 / 0.17614 | 0.99230 | 0.99275 | 0.99245 |
| Transformer block 5 | 0.01580 / 0.15467 | 0.99200 | 0.99266 | 0.99237 |
| Final layer normalization | 0.00022 / 0.00223 | 0.96263 | 0.96226 | 0.96193 |

The final hidden tap retains a larger directional difference. Backpropagating through the full model reweights coordinates by the student Jacobian. The transformer blocks and embeddings dominate the full Euclidean norm on these states, which explains why the full cosine exceeds 0.99 even though the raw tap cosine is about 0.962. The measurements cover one seed and one correlated fit batch revisited at three states. They give neither a between-seed interval nor a learning outcome. The auxiliary conditions recorded before measurement passed for live/finite gradients, stable matched strength and magnitude relative to KD. Zero of the three states passed the auxiliary ≤0.99 directional cutoff. [Protocol](PROTOCOL.md) · [Per-layer signed gradients and checks](observed.json)

## Exact circuit change and gradients

Let z be the 32 consecutive equal-width hidden-bin means of one valid token, divided by √32. With raw student width 384 and teacher width 768, each bin contains 12 and 24 coordinates respectively. Wire j receives the sum of bins j, j+4, …, j+28. All four windows contain 128 actual tokens with zero padded positions. Both circuits start at |0000⟩. Each block applies the four Ry rotations R(a) and then the ascending 0→1→2→3 CNOT staircase C. The measured similarity is squared global overlap. R1 prepares CR(a)|0⟩ and has the closed form ∏ⱼcos²((aⱼ−bⱼ)/2). R2 prepares CR(a)CR(a)|0⟩. Its final common C cancels in the overlap. The internal staircase connects the two tied rotations and changes its derivatives. R2 still sees only the same four grouped angles.

For adjacent wires, denote prior and new bra/ket prefix parities by (u,v) and (x,y). Set f(a,0)=cos(a/2), f(a,1)=sin(a/2). The exact 4-by-4 transfer matrix has entries f(aⱼ,u⊕x) f(bⱼ,v⊕y) Ry(bⱼ−aⱼ)[x,y]. Multiply the four matrices between the initial parity row (1,0,0,0) and the all-ones terminal column, then square the scalar overlap. Differentiation sums both tied rotation occurrences and both endpoints. For each of four ordered edges its scalar Huber cotangent is clip(Kstudent−Kteacher, −1, 1)/4. The repeated edge contributes twice. Its raw pullback multiplies by 1/(12√32) on each student coordinate in the corresponding wire group. Student parameters receive the transpose model Jacobian applied to these signed contributions. [Detailed transfer and reference derivative](../language_efficiency/DERIVATION.md)

Across all three states and both circuits, independent dense and algebraic pair score differences were at most 5.97×10⁻⁷, and raw student Huber-gradient discrepancies were at most 1.81×10⁻⁹ (limits 3×10⁻⁶ and 3×10⁻⁷). Differentiating with respect to a live teacher-input challenge produced no gradient. The student received zero relation gradient at every unselected offset. Independently retained historical CPU ordinary-KD and weighted R1 gradient norms matched to 1.6×10⁻¹⁵ and 6.3×10⁻⁸ relative error. The evidence includes all signed 4×384 tap gradients for every case. [CPU executable](study.py) · [Arithmetic verifier](verify.py)

## Lineage, exposure and bounds

The corrected native W2 C01 stage-1 record includes 11 completed ordinary-KD/dense-R1 fits. The retained language-c01 trial directory contains 12 KD/dense-R1 names. The M1 completion receipt lists only ordinary KD and trig R1, two seeds each. Those legacy outcomes were available before this comparison. The previous EFF-LM-01 return at `29976288efd759ce41a4da60123a2b53f6d04ef7` includes three disposable dense R2 and three analytic R2 one-step updates from identical initialized states on 319 fit tokens. It includes zero development scores. No scored native R2 training endpoint was located in these declared W2 archives. The existing R2 fit timings and native parity cannot predict downstream quality. Legacy fixtures, source files, model/checkpoint hashes and conditions are retained in the evidence. [BASE-002 stage-1 record](../../../research/evidence/BASE-002_D1-W2-v2-stage1.json) · [Frozen exposure record](PROTOCOL.md)

The native code is `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e`. The protocol commit was 27b3763 and the coordinator gate was recorded at 9e25706. Before seeing any new gradient, the first execution stopped when source verification found a later edit to the worktree's relation module. Run `b72ebb7c4bbba422e79ef14ae6f133b38f56be9a` used the pinned native checkout instead. It began 11:02:02.246 UTC, emitted the first complete state direction at 11:02:22.470 and finished all three at 11:02:52.329 on 2026-11-22. Peak working set was 1,963,196,416 bytes, logical CPU 6, one thread. Offline FP32 teacher/student and FP64 dot-product accumulation were used. The archived terminal students originated in mixed-precision GPU fits. No optimizer update, new development score, reserved input or physical quantum measurement occurred. Testing hardware usefulness requires an independently replicated learning benefit versus both ordinary KD and a strength-matched classical control. The four-wire R2 kernel here already has an exact inexpensive classical contraction.

Run `python -B workstreams/tensor_networks/language_circuit_fit/verify.py` to check the saved signed tap data, reconstruct the full model Gram matrix from disjoint layers and reapply the gate. For a CPU model replay, use the project environment and commands below. The optional QRKD_CIRCUIT_NATIVE_ROOT environment variable locates a clean native checkout of de70cf1. Output goes into an existing scratch directory. [Complete run and model bindings](observed.json)

~~~powershell
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/tensor_networks/language_circuit_fit/study.py C:/Users/Ryaan/Desktop/qrkd/artifacts $env:TEMP
~~~
