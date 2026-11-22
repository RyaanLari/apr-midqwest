# Independent EXT-005 review · 2026-11-22 UTC

I recommend accepting EXT-005 for its frozen-feature MNIST pilot. An independent implementation reconstructed every cached teacher value, reproduced a live weight update and replayed the five training arms at all three seeds. The cached-fidelity and classical-target controls produced the same number of correct validation predictions at each seed. This establishes implementability and a measured cost difference for these probes. E04 and downstream learning comparisons remain open. [Frozen review scope](../ext005_review/PROTOCOL.md) · [Original extension protocol](../../../research/protocols/EXT-005-V1.md)

## Teacher targets and student derivative

All six canonical files matched the retained SHA-256 and byte-count records before and after replay. The review accessed only BANK-001 MNIST fit and validation at step zero. The 256 fit and 1,024 validation source-image identities were disjoint. I regenerated the 1,024 fit and 512 validation pair ranks and the separate 64×32 image and pair minibatch draws. Their exact endpoint order and both draw digests matched. The two frozen target contexts bound the teacher checkpoint, bank manifest, cohort, view, layer, 192-to-32 preprocessing and kernel. Public lookup preserved repeat and reverse occurrences and rejected incorrect digests, incompatible teacher provenance and absent endpoints. [Raw identities](../ext005_review/measurements.json) · [Implementation](../ext005_review/verify.py)

I recomputed teacher statevectors directly from the 32 consecutive bin means by building the four-wire Ry tensor product, mapping each basis index to its successive prefix XORs, and applying the tied second Ry tensor product. The final common CNOT staircase cancels in the global overlap. All 1,536 pair fidelities matched the stored scalars within 1.56×10⁻¹⁵. The separate Gaussian reference matched all 1,536 classical targets within 1.12×10⁻¹⁶. Fit fidelity targets had mean 0.998315 and sample SD 0.001840. Fit RBF targets had mean 0.999937 and sample SD 0.0000572. The frozen permutation changed 1,023 fit assignments and all 512 validation assignments while preserving their respective target multisets. These quantum-derived targets came from a deterministic classical calculation of the written circuit. [Full cache comparison](../ext005_review/measurements.json)

For student embeddings z, the Gaussian derivative for each ordered pair is proportional to (zᵢ−zⱼ) times its scalar kernel, clipped Huber residual and −2/(32P). I accumulated both endpoint contributions, propagated through tanh into the trainable adapter, and independently differentiated the task cross-entropy. For seed 11807 the first relation-only weight gradient norm was 2.08549×10⁻⁴ and the maximum component discrepancy was 8.15×10⁻¹⁹. A reversed/repeated-pair test agreed to 9.83×10⁻¹⁹ and a directional finite difference to 4.49×10⁻¹⁶. The cache returned detached teacher labels. [Student VJP measurements](../ext005_review/measurements.json)

I stepped an actual Adam optimizer on the combined objective and independently reconstructed its bias-corrected first update from the manual gradients. The maximum weight discrepancy was 9.37×10⁻¹⁷. The adapter update had L2 norm 0.33087 and differed from the task-only update by 0.007624. This verifies a relation contribution to the update despite the target distribution's small spread. [Update check](../ext005_review/verify.py)

## Matched probe outcomes and costs

The replay used fresh seed-matched affine–tanh adapters and classifiers, independent student fidelity evaluation, reconstituted teacher targets, and the regenerated minibatches. Each of the 15 probes completed 64 Adam steps. All initializer fingerprints matched. Across the 15 final validation comparisons, maximum absolute deviations were 2.23×10⁻¹⁶ in cross-entropy, 2.09×10⁻¹⁷ in assigned-target Huber loss and 5.56×10⁻¹⁷ in common-target MSE. Every validation hit count matched exactly. [Machine-readable replay](../ext005_review/measurements.json)

| Supervision | Validation hits / 1,024 at seeds 11801, 11807, 11813 | Mean final CE | Original median 64-step loop, s |
| --- | --- | ---: | ---: |
| Task CE | 574, 600, 583 | 1.467379 | 0.861 |
| Classical teacher RBF → student RBF | 575, 600, 583 | 1.468613 | 1.127 |
| Cached teacher fidelity → student RBF | 575, 600, 583 | 1.468602 | 0.975 |
| Cached teacher fidelity → student fidelity | 576, 595, 586 | 1.486406 | 1.869 |
| Permuted cached fidelity → student RBF | 575, 600, 583 | 1.468601 | 0.983 |

Relative to the original-form student fidelity comparator, changing to student RBF produced −1, +5 and −3 correct-image differences. Relative to task-only it produced +1, 0 and 0. The classification sensitivity of these three fitted adapters is too low to establish distinctive learning utility for the intact teacher targets. The target permutation shuffled scalar labels across pair IDs. No example-level prediction agreement or significance claim follows from equal counts. [Producer's stored comparisons](../../../research/evidence/EXT-005-V1.json)

The original 15 timed optimizer loops summed to 22.710 s. On 32 pair occurrences (31 unique), the five warm relation-only forward/backward samples had medians 2.726 ms for the Gaussian student and 13.671 ms for the dense fidelity student, a ratio of 5.015. The 64-update median loop ratio was 1.917. Both relation arms used the same offline teacher cache. Each queried 2,048 teacher-target entries per seed, and only the original-form student executed 2,048 live student fidelities. The fit teacher-fidelity cache contained 103,673 bytes and validation contained 52,042 bytes. The 5.930 ms cold teacher median pertains to 31 distinct target pairs. The separately measured full-fit generation, serialization and verified load totaled 74.328 ms. Cache generation, shared prior feature extraction, online relation costs and recorded loop durations therefore have different denominators. [Cost receipts](../ext005_review/measurements.json) · [Full original measurements and scopes](../../../research/evidence/EXT-005-V1.json)

## Reproduce and interpret

Producer tip `a6d05fed8c4087e41fb86d0c8ae20d0ca23bb933`. Review run `EXT-005-TN-R1-20261122` used clean independent code `cc46b43c6de6d1b55c8a4b82a2c4dc845adf8094` on logical CPU 2 with one numerical thread. The measured section took 13.896 s with 428,941,312 bytes peak process working set. The archive contains a 13,444-byte receipt with SHA-256 `cff567b39c5a19a1ef14027999369cc2d49ebc3cfd9bda42308aa05609bde1f4`. [Structured recommendation](../ext005_review/REVIEW.json)

```powershell
& 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe' -s -B -X utf8 workstreams/tensor_networks/ext005_review/verify.py C:/Users/Ryaan/Desktop/qrkd artifacts/EXT-005-independent-replay
```

The trainable components were a shallow adapter and classifier on fixed initialization-stage activations, with a warmed teacher and one official-training-source development partition. Full encoder training, protected generalization, comparative quality with a strong full-scale teacher, and hardware utility require other evidence. No GPU, physical shots, or external execution was used. [Producer report](../../reproduction/reports/EXT-005_V1.md)
