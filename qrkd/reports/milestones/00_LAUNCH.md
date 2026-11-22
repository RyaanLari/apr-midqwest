# R0 · QRKD campaign launch

Recorded 2026-11-21 in America/Chicago. The smoke run uses a UTC timestamp dated 2026-11-22.

The campaign asks three distinct questions about Quantum Relational Knowledge Distillation (QRKD). Can the published student gains be reproduced? Can a classical algorithm compute the same quantum-derived similarities or produce the same learning benefit? Can physical quantum hardware improve the end-to-end cost of reaching a given student quality? These questions require different tests. [Science programme](../../docs/SCIENCE.md) · [Frozen question catalogue](../../research/questions.json)

QRKD trains a smaller student model to imitate patterns of similarity between examples in a larger teacher model. A quantum feature map turns each example’s hidden features into a quantum state, and the squared overlap gives a similarity score called a fidelity kernel. Training compares teacher–teacher similarities with the corresponding student–student similarities. The derivative of that discrepancy is what lets the optimizer change the student’s weights. The campaign will check both the similarity values and those derivatives before drawing conclusions about training. [Scientific interfaces](../../INTERFACES.md) · [Evaluation protocol](../../docs/EVALUATION.md)

## Evidence at startup

Catalogue validation passed for 30 questions and 46 parent tasks. The starter implements a small exact state-vector simulator and operational tooling for manifests, campaign state, and reporting. Its smoke run passed 10 of 10 numerical checks on clean commit `1644b1c77b48f1e374f74a9108a35fba3052a716`. These checks exercise elementary identities, including cancellation of a common final unitary from the fidelity overlap and a case where an internal entangler changes the overlap. The smoke checks are not training results. [Starter verification](../0000_STARTER_VERIFICATION.md) · [Smoke configuration](../../configs/experiments/smoke.json)

The fresh smoke result and manifest are retained in the canonical checkout under `artifacts/smoke-20261122T043225Z-ef04ac45/`. The reporter verified the result and config SHA-256 values against the manifest. The manifest records Python 3.11.5 on Windows and a successful completion. This was a classical simulation check. Across the 25 one-repetition cases, the exact simulator and analytic overlap formula differed by at most \(3.33\times10^{-16}\), within the configured \(10^{-10}\) tolerance. A separate two-repetition case differed from the one-repetition formula by approximately 0.21674 in fidelity.

| File | SHA-256 |
| --- | --- |
| `configs/experiments/smoke.json` | `2d02ebfad7cd8b79baebc5700a564874d593102990d135f83b0438f194d93fa9` |
| `artifacts/smoke-20261122T043225Z-ef04ac45/smoke_results.json` | `ff10726956e78945b68768e9687016fd2cf969384ff6f5a537f30c4baa68cf17` |
| `artifacts/smoke-20261122T043225Z-ef04ac45/manifest.json` | `50f76fc95b5c4d1a46b06015b03f1f717d32e3a7e4f063a426f16beb8909474f` |

The coordinator’s first Windows bootstrap test run hit four Git fixture errors, one missing symlink-creation privilege, and one report-viewer newline mismatch. The repaired run at `f08a2dec66d87a9d69ab25fd3c09deaad390b172` discovered 43 tests, of which 42 passed and one was skipped for the symlink privilege. The operational record is `research/evidence/bootstrap-20261121.json` in that canonical commit. It includes the exact commands and seven registered-worktree checks.

The written open-chain circuit suggests an analytical claim to test. With one controlled-NOT crossing a particular cut per repetition, the rank needed to represent the quantum state across that cut should grow by at most a factor of two per repetition. The resulting proposed matrix product state bond bound is \(2^r\) for \(r\) repetitions, independent of qubit count at fixed \(r\). Verification calls for a scoped proof, independent review, and numerical checks of an implementation and its input derivatives. This launch records the hypothesis for the written topology. [Scientific programme](../../docs/SCIENCE.md#conditional-mps-bound) · [Task catalogue](../../research/tasks.json)

## First assignments

| Task | Questions | Purpose |
| --- | --- | --- |
| SRC-001 · Reproduction | A01 | Pin public primary-source versions and identify circuit, setting, and result discrepancies. |
| BASE-001 · Classical baselines | C01, C02 | Build reference losses and classical similarity functions with independent checks of values and derivatives. |
| EXP-001 · Experiments | F01, A04 | Verify a complete local run manifest and its timing and memory instrumentation. |

Coordinator state recorded all three tasks as running at 04:36:35 UTC. The independent reviewer was dispatched to examine the three outputs, with the tensor-networks role assigned an independent baseline reference and the quantum-extensions role assigned a third-party source cross-check. The launch inputs are `state/campaign.json` and `state/agents.json` at canonical checkpoint `f08a2dec66d87a9d69ab25fd3c09deaad390b172`.

Source provenance comes first because a comparison between two kernels cannot establish that two backends compute the same kernel. Verified reference losses and recorded resource usage will support a matched training pilot once its prerequisites are accepted. The first learning comparison will need distinguishable task-only, ordinary output distillation, and relational methods under the same training and evaluation protocol. [Task catalogue](../../research/tasks.json) · [Evaluation protocol](../../docs/EVALUATION.md)

## Resources and delivery

The reporter confirmed a local NVIDIA GeForce GTX 1650 with Max-Q Design, 4096 MiB listed memory, and driver 546.29 via `nvidia-smi`. This is a GPU inventory observation. The recorded CPU is an Intel Core i7-1065G7 with four physical cores and eight logical processors. The experiments role owns any GPU training and will audit available libraries and usable resources. The coordinator logged a local CUDA software installation in progress and no GPU training jobs at 04:39:41 UTC. See `state/capabilities.json` and `state/jobs.json` in the canonical launch commit. The campaign starts with USD 0 authorized for paid cloud GPU and paid quantum processor use. Physical-device results require authorized device access and actual job records. This milestone contains no device performance measurement or hardware forecast. [Campaign configuration](../../configs/campaign.json)

The coordinator verified seven concurrent native children and checked the model and reasoning effort for each role through native turn metadata. The coordinator used GPT-6.2 Astra with max effort during launch. The project profile requests high effort. The reporter used GPT-6.2 Sol with medium effort. Baselines and experiments used GPT-6.2 Sol with high effort. Reproduction used GPT-6.2 Astra with high effort. Tensor networks, quantum extensions and review used GPT-6.2 Astra with xhigh effort. See canonical `state/agents.json` and `state/capabilities.json`.

The native Goal was active with an effective allowance of 1,000,000,000 tokens. At 04:39:41 UTC its cumulative counter showed 761,659 used and 999,238,341 remaining. Descendant coverage is unverified. Aggregate campaign usage and remaining account quota are unknown. See canonical `state/budget.json`.

The live reports are at `C:\Users\Ryaan\.codex\worktrees\qrkd-reporter\qrkd\reports` on `agents/reporter`, with native reporter thread `01a20187-1632-7d82-8415-87b993c42338`. The canonical checkout is `C:\Users\Ryaan\Desktop\qrkd`. At launch the mirror’s baseline is `1644b1c77b48f1e374f74a9108a35fba3052a716`, which contains the starter report placeholders. The launch agent registry records a null mirror checkpoint before delivery of R0. [Reporting contract](../../docs/REPORTING.md)

## Reproduce the checks

From the canonical checkout, use the following commands. Use the original baseline commit in a separate checkout to replicate the exact smoke run’s code state.

```powershell
& 'C:\ProgramData\Anaconda3\python.exe' -X utf8 scripts/qrkd.py validate
& 'C:\ProgramData\Anaconda3\python.exe' -X utf8 scripts/qrkd.py smoke
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```

The generated [status snapshot](../STATUS.md) reflects canonical state at render time. Scientific reviews will accompany accepted research evidence.
