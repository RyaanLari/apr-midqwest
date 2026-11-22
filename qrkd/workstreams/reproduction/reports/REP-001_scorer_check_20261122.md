# REP-001 scoring verification • 2026-11-22

The selected-row scorer passed its development checks on CPU at 2ba85118f0569ee3db684eb1c0a2501f02f958c8. The signed REP-only population contains 4,027 MNIST and 3,953 CIFAR-10 examples. Both compact JSON file hashes and ordered uint32-BE sequence hashes matched their independent custody records. The incomplete 92-checkpoint panel was rejected with 86 endpoints missing. The one-use authorization remained unused.

| Check | Observation |
| --- | --- |
| Synthetic IDX, unsorted IDs 9, 1, 5, 0 | The classifier produced one correct of four. Guarded streams allowed just four data ranges plus each header. Reordering, duplication and incorrect content hashes were rejected. |
| Public CIFAR-10 training batch 1 | Six selected records matched independent pickle decoding, including rows adjacent to label-frame boundaries. The guarded paths read 18,432 pixel bytes, 12 bytes of label frames and 218 bytes of metadata. |
| Registered MNIST teacher | The epoch-ten checkpoint with SHA-256 37c58ce9f4959c9a5ac68603f14710ab49808c16351a6ff91f03b829faac5731 matched the validated model architecture, data contract, role, seed, config and tensor-state fingerprint. Four synthetic images passed through the model. A changed seed and changed checkpoint digest were rejected. |
| Materiality decision | Five equal paired effects exactly on the +1 percentage-point boundary remained unresolved. Moving one extra correct answer per seed in either direction yielded the respective strict decisions. |

Raw evidence is held in the reproduction worktree under `artifacts/rep001-v1-scorer-dev-20261122`. The first frozen check at d4cea3f750ee426f0f495fc3e3bec9f9a1f28c29 has SHA-256 f3792a5b217bfc4f21eca6a8b02c8f64c15e9e1300456686829a3e289cb2f99a. The expanded check at 2ba85118f0569ee3db684eb1c0a2501f02f958c8 has SHA-256 2aff548648dae2998d945cc1f5810dc7e7601d7945f0681c378487148c96f83b. The tracked evidence is the exact expanded JSON. Reproduce the CPU verification using the command in `workstreams/reproduction/rep001/SCORER.md`, an incomplete development queue and a fresh output file.

The real scoring episode remains pending the complete panel or a registered resource stop. The reader binds the historically verified whole source size and digest and hashes selected image bytes independently. The selected label digest is captured at authorized use. The development replay read zero official image or label bytes and executed zero official model calls.
