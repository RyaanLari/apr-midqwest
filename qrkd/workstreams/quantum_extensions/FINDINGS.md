# Quantum extensions workstream findings

## SRC-001 supplementary cross-check, 2026-11-22 UTC

MerLin's public MNIST and CIFAR-10 experiments compare squared-cosine and photonic Fock-state kernels on four-coordinate hidden vectors. Source inspection identifies a complete batch Gram loss and an additional logit-KD term in the QRKD-versus-RKD comparison. The upstream histories agree with all 12 final accuracy rows in the two reports. Reproducing the paper's Ry/CNOT experiment from these rows would require its actual feature adapter, circuit, loss weights and resolved evaluation settings. The original author code remains unverified. [Task report](reports/SRC-001_merlin_public_01.md) · [Source hashes](src001_sources.json)

Status is a static corroboration submitted for the source task. The reproduction workstream owns SRC-001, and the independent reviewer and coordinator own review and acceptance.

## SRC-002 derivative and trainer audit, 2026-11-22 UTC

Three real-engine seed groups show that MerLin's photonic and Qiskit branches change the forward loss after a perturbation but contribute no gradient to the student update. Squared cosine has the required derivative on the tested rows. One minibatch through the original trainer also shows that disabling KD, distance and angle bypasses the kernel loss entirely even when its weight is positive. The historical training environment and original authors' implementation remain unresolved. [Task report](reports/SRC-002_P1.md) · [Evidence manifest](../../research/evidence/SRC-002-P1.json)

## EXT-001 bounded candidate registry, 2026-11-22 UTC

Eight extension/control IDs define factorized contrasts on gate axes, depth, connectivity, observable support and spatial feature placement. Ten tiny ideal-state fingerprints pass the construction checks. Their learning signal, raw-input gradient quality, approximate classical alternatives, shot costs and held-out utility remain for downstream tasks. [Registry](../../research/specifications/extensions/EXT-001-R1.json) · [Verification and disposition](reports/EXT-001_R1.md)
