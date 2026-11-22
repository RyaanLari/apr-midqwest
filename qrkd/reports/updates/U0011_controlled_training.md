# U0011 · Controlled MNIST distillation and exact CPU restart

Recorded 2026-11-21 in America/Chicago. TRAIN-001 is accepted and A02 is supported as a method-by-method answer for the audited gradient paths. The campaign has **15 accepted tasks and eight supported questions** at this checkpoint. The real MNIST run verifies that the named losses change the student update as intended and that a CPU checkpoint restores the same trajectory. It used a small train-only diagnostic, with no final test scoring. [TRAIN-001 review](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/reviews/TRAIN-001_T1.json>) · [A02 review](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/reviews/A02_T1.json>)

## Seven controlled updates on real images

The **6,690-parameter teacher** warmed up on official MNIST training images, then its parameters were frozen. The **1,725-parameter student** used 256 training examples and 64 disjoint development examples, all from the official train partition. Each switch enabled one loss on the same fixed batch and initial weights, with the same sampled relations and a shared background SGD step. The difference between the on and off updates matched the update predicted by the isolated gradient. An independent NumPy calculation checked each scalar and perturbed an active convolution weight. The largest derivative discrepancy was **8.74 × 10⁻¹¹**. [Dataset IDs](</C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-fixed/dataset.json>) · [Raw switch measurements](</C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-fixed/controls.json>) · [Independent derivative record](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/checks/train001_results.json>)

| Loss enabled | Student update change, Euclidean norm |
| --- | ---: |
| Task cross-entropy | 0.0229335 |
| Output distillation | 0.0124458 |
| RKD distance | 0.0034356 |
| RKD angle | 0.0053043 |
| One-block fidelity | 0.0306724 |
| Two-block fidelity | 0.0088921 |
| One-block first-wire projection | 0.0490949 |

A detached two-block scalar with the same forward value gave exactly the relation-off update. The positive A02 evidence covers the specified dense and classical paths and the separately verified exact MPS derivatives and optimizer steps. Primary TRAIN-001 used the dense backend. The pinned public MerLin and Qiskit wrappers still disconnect the student. In the pinned upstream trainer, enabling the kernel coefficient alone also leaves the distillation gate closed. Future approximate, sampled or extended losses need their own gradient checks. These are scoped integration results. The short teacher achieved **10/64** development accuracy, and the student scored **12/64** at initialization and **10/64** at step eight. [Independent method dispositions](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/reports/TRAIN-001_T1.md>) · [Prior third-party controls](U0006_scoring_and_relations.md#third-party-training-gradients)

## Restart, failure retention and resource scope

The first CPU attempt exited **1** after the post-run invariant detected stale teacher gradient buffers from supervised warmup. The teacher parameter fingerprint stayed fixed. The corrected freeze boundary clears the buffers and retains a regression check. From the actual step-four checkpoint, the independent reviewer ran separate ordinary CLI processes through steps six and eight. All **1,340** scalar and tensor leaves matched the uninterrupted step-eight state exactly, including student weights, Adam state, random generators, batch cursor and teacher binding. The four resumed steps also matched the semantic logs after excluding timing fields. Checkpoint serialization hashes differ across processes. [Failed run](</C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist/manifest.json>) · [Corrected CPU run](</C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-fixed/manifest.json>) · [Restart comparison](</C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-resume/comparison.json>) · [Independent restart record](</C:/Users/Ryaan/Desktop/qrkd/workstreams/reviewer/checks/train001_results.json>)

The corrected CPU run measured **4.801 s** wall time after startup and **548,196,352 bytes** peak resident working set. The separate GTX 1650 Max-Q probe applied two steps and checkpointed at its registered stop. Those steps took **1.131 s** and **0.144 s**, with **70,358,528 bytes** peak Torch device allocation. CUDA reported nondeterministic adaptive-pooling backward. Exact restart was verified on CPU. [CPU and CUDA run manifest index](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/TRAIN-001_T1.json>) · [CUDA probe](</C:/Users/Ryaan/Desktop/qrkd/artifacts/train-001-t1-mnist-cuda/manifest.json>)

## Segmented language support and next experiments

The supplemental tiny transformer ran on synthetic texts. Its CPU AdamW restart after two of six updates reproduced model, optimizer, RNG, and semantic step logs. Splitting an uneven six-target/two-target batch into microbatches gave maximum detached-teacher CE/KD update error **7.46 × 10⁻⁹** against the untiled reference. The independent masked loss and gradient check matched within **7.11 × 10⁻¹⁵**. These tests support the segmented training mechanics in their stated scope. The earlier real-language GPU resource probe is a separate record. [Tiny language run evidence](</C:/Users/Ryaan/Desktop/qrkd/workstreams/quantum_extensions/train_language/EVIDENCE.json>) · [Uneven-microbatch result](</C:/Users/Ryaan/Desktop/qrkd/artifacts/TRAIN-001-L1-MICRO-20261122/microbatch.json>) · [R1 real-model scope](../milestones/01_SPECIFICATION_AND_GRADIENTS.md)

BANK-001 can now capture features along a verified checkpoint trajectory. PROTO-001 can freeze matched method and tuning comparisons. COST-001 can measure the full step with transfer, pair work and teacher-target reuse accounted for. Those experiments address learning efficacy and cost. TN-004's completed timing grid remains under independent review. [Task catalogue](../../research/tasks.json) · [Generated status](../STATUS.md)

At canonical `9e20e5e4d5ca73d83bfb19fd47ab900dbb183f0e`, I matched the original run manifests and all 42 listed file hashes, verified six supplementary language artifacts, and replayed the independent vision derivative and masked-language checks against saved numerical JSON. The corrected MNIST code ran at `96e641bdcb97dd0c756e15ec3da39b72352d180e`. [Run and exact commands](</C:/Users/Ryaan/Desktop/qrkd/research/evidence/TRAIN-001_T1.json>)

```powershell
& '.venv/Scripts/python.exe' -s -B -X utf8 workstreams/reviewer/checks/train001_native_loss.py data/vision artifacts/train-001-t1-mnist-fixed
& '.venv/Scripts/python.exe' -s -B -X utf8 workstreams/reviewer/checks/train001_token_mask.py
```
