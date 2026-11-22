# GEOM-001 G1 — factorized MNIST development screen

Protocol scope is C04 geometry exploration under accepted BANK-001-B1 and PROTO-001 P1/A1. The screen, short trajectory and full-dose selection have distinct evidentiary roles. None consumes an official confirmation group. The configurations and selection checks are frozen before opening activations.

## Data and frozen dose

Use only official MNIST training IDX bytes verified by the existing training loader. In the coordinator's qualified ledger, open and use the 8,192 train and 2,048 development IDs. Select fit step 0 bank rows intersecting the authorized train IDs. Select validation steps 0 and 4 bank rows intersecting authorized train or development IDs and record each row's lane. Preserve stored lexical ID order and take consecutive complete batches of 16. Drop only incomplete tail rows, record IDs and reason. The same validator IDs and pair seeds apply at both checkpoints. Do not inspect BANK late features for fitting or choice. Capture the genuine earlier tap and task/KD feature gradients by forwarding the retained TRAIN-001 teacher and student models on those same authorized rows. Compare the recomputed native late tap with the accepted bank within 2e-6 absolute, and preserve early/late tensors, label IDs and gradients. The source development labels are used only in diagnostic gradient and later evaluation computations.

The short trajectory is preregistered as a provisional one-seed, 16-update Adam run on PROTO-001 train identities. It uses a freshly initialized teacher warmed for 32 CE-only Adam steps on P1 train IDs with seed 38922 and teacher-order seed 40809. The same resulting checkpoint is frozen for all short arms. This qualifies live controls at a short training dose before the full shared comparative teacher and C01 selection. Fix student initialization, sample order, pair/clause seeds, compute duration in steps, optimizer, CE/KD and train/dev views across all arms. Score all 2,048 development IDs by total correct and summed CE after the fixed last step.

The full-dose phase uses 128 batches of 16, two paired development seeds 104729 and 104759, Adam .001, fixed task CE coefficient .5 and temperature-2 T² KD coefficient .5. Before opening this phase it requires the exact BASE-002 ten-epoch shared teacher checkpoint and immutable setup identity, the eligible winning MNIST equal-trial C01 R1 slot and its signed settings. If either upstream dependency is missing, preserve the short and bank results and keep P1 selection pending. Confirmation for C04 requires the independently authorized future vision and language lane and full eight paired seeds. No C04 closure is available from G1.

## Fixed one-factor comparisons

Use four images per consecutive group, dense r=1 fidelity on four wires, Huber delta 1 with a mean over explicit ordered pairs. Per-image spatial values are averaged within each declared group first. Flatten in CHW order. Multiply both sides by the same scale divided by sqrt(192). Keeping the denominator fixed means alternative widths, pooling and norms need their effective angular scales measured. Keep the base sampled eight ordered pairs as a prefix when adding the remaining eight. A true teacher relation matches identical whole-group membership across networks. A negative-control derangement moves each teacher group as a whole; all pair occurrences of that group keep the same mapping.

| Factor | Base for bank and short diagnostic | Alternate |
| --- | --- | --- |
| Layer | trunk.relu3 native 12×4×4 on both sides | trunk.down4 native 4×4×4 student and 18×4×4 teacher |
| Pooling | Native 4×4 grid | Spatial 2×2 mean pooling to a 2×2 grid |
| Normalization | None | Per-group row L2 with epsilon 1e-12 before common scaling |
| Pair count | First eight ordered group pairs including possible self pairs | All 16 in the same nested order |
| Loss scale | Lambda .1 | Lambda .025, or .1 when the eventual C01 base wins at .025 |
| Input scale descriptive | Slot scale 1 | Slot scale 2, or 1 when the eventual base has 2 |
| Correspondence descriptive | True whole-group IDs | One seeded whole-group derangement |
| Background anchor | CE and KD | CE and KD without relation |

Retain an observed bank map of raw relation loss, weighted live gradient norm, KD/task gradient norm and cosine, widths and all nonself kernel values. Source representations at different layers are different spaces. Pooling changes feature width and effective angles, and the pair-count perturbation changes realized self-pair fraction. Treat bank correlations as diagnostic. Comparisons of learning use matched actual training and differ by exactly one registered factor. Conditional axis estimates at the base do not identify interactions.

## Selection

A factor replacement qualifies for training if at least 80% of its registered validation cells have finite weighted live feature-gradient norm above 1e-10. The base must qualify. Train every qualifying single-axis replacement, the base, and the fixed KD anchor in the short phase. The two descriptive controls add their own rows subject to the same threshold. Report every ineligible/failing setting. For the shared 128-update phase, rebase the same fixed factor levels on the winning C01 slot, retain all qualifying P1 replacements, and keep descriptive controls separately identified. No favorable-sign filter, post-result rule change or threshold ranking is used to discard trained candidates. Report paired development effects with all seed scores and label them development evidence.

One CPU numerical thread, no GPU use, QPU, paid resources or outside datasets. The concurrent REP process remains unchanged. Candidate, input, checkpoint, output and script hashes are preserved in ignored raw evidence and indexed for review.
