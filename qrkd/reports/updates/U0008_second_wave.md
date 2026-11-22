# U0008 · Second wave and first-hour synthesis

Recorded 2026-11-21 in America/Chicago at the first-hour reporting checkpoint. Twelve parent tasks are accepted. Five questions are supported within their reviewed scopes, 24 remain open, and F05 remains resource-blocked. The latest acceptance, EVAL-001, enables TRAIN-001 to integrate the accepted evaluator, reference backend, feature and baseline choices on real inputs. [R1 specification and gradients](../milestones/01_SPECIFICATION_AND_GRADIENTS.md) · [Live status](../STATUS.md)

## Evidence added in the second wave

| Task | Evidence added | Next decision |
| --- | --- | --- |
| SPEC-002 | Token-weighted evaluation and exact-once target ownership passed an independent model-free oracle. The corrected checker pins the original archive inventory. [Scoring results](U0006_scoring_and_relations.md#language-evaluation) | Formal A04 review of the deployed path. |
| SRC-002 | The pinned MerLin and Qiskit wrappers disconnected student features. The squared-cosine control passed the derivative and optimizer checks. [Third-party results](U0006_scoring_and_relations.md#third-party-training-gradients) | Keep the unmodified detached paths outside student-gradient comparisons. |
| THEORY-001 | Full similarity equality identifies sampled feature geometry up to an isometry. A shared readout can still give different predictions, even in a complete observed population. B05 is supported for that characterization. [Exact relation witness](U0006_scoring_and_relations.md#what-matched-relations-can-establish) | Test whether the relation term helps when task or output supervision also constrains the student. |
| REF-001 | Dense values and 1,200 input partials passed independent checks at widths through 10 qubits for the three written kernels. [Dense numerical evidence](U0007_dense_and_extension_design.md#dense-circuit-values-and-student-gradients) | Compare the same circuit with an independent MPS implementation. |
| EXT-001 | Eight candidate rows, seven contrasts, within-batch cold-shot accounting, and transitive tie rules are frozen ahead of screening. [Design rules](U0007_dense_and_extension_design.md#extension-proposals-and-fair-shot-comparison) | Test signal and controls before promotion. |
| EVAL-001 | Thirteen learning paths matched independent checks. Deliberate faults exposed silent gradient attenuation, the wrong projection and target-self scoring. [R1 failure injections](../milestones/01_SPECIFICATION_AND_GRADIENTS.md#a02--a-loss-value-can-look-correct-while-the-student-gradient-is-wrong) | Integrate the live paths and verified segmented scoring in controlled training. |

The real-model diagnostics supply two immediate limits for experiment design. Float32 packed GPT-2 exceeded its all-logit tolerance, so the production path uses segmented scoring. The measured local GPU could apply the registered train-only updates with a checkpointed full-vocabulary head after the direct allocation ran out of memory. These findings narrow the next runnable comparison. They provide no held-out student learning result. [R1 packed-model and resource records](../milestones/01_SPECIFICATION_AND_GRADIENTS.md#a04--a-target-belongs-to-one-predecessor-and-one-scoring-window)

## Priorities for the next wave

1. Run TRAIN-001’s controlled training integration with the verified segmented evaluator and differentiable losses. Check that a student update depends on the selected relation term while the teacher remains fixed, and retain exact input identities and memory traces.
2. Complete the formal language-path review and A04 disposition. Keep the float32 packed failure and float64 result linked to their separate protocols.
3. Complete the independent TN-003 disposition and compare dense and MPS costs at fixed repetitions in TN-004. The accepted rank theorem predicts a compact representation. The experiment must verify the implementation and its measured scaling.
4. Continue EXT-003’s synthetic controls before using the candidate registry for feature-bank screening. The shot rules and ranking are frozen. Signal, utility and feasible measurement cost remain empirical questions.

## Goal accounting and resource boundary

Canonical reconciliation found **14 exactly aligned snapshots** across two traces. All eight distinct thread feeds increased between the first and last aligned observation. Their deltas sum to **320,067**, the same increase as the native Goal. Between two aligned observations with only the reporter feed changing, both counters rose by **9,029**. This provides direct evidence of descendant inclusion for the observed seven children and coordinator. The latest aligned total in that record is **2,712,699**. Future enforcement and provider-wide quota remain unverified. Physical QPU work remains blocked by the frozen zero-shot allocation. [Native accounting reconciliation](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/native-accounting-reconciliation.json>) · [Scoped budget ledger](</C:/Users/Ryaan/Desktop/qrkd/state/budget.json>)

The wave acceptance checkpoint is `ed8eccdce111927fab8cc47abd8b6ec3a248c600`. [Reproduction commands and new evidence](../milestones/01_SPECIFICATION_AND_GRADIENTS.md#gpu-feasibility-probe-and-verification) · [First wave](U0005_first_wave.md) · [Task catalogue](../../research/tasks.json)
