# EFF-LM-01 CPU validation and remote handoff

The portable benchmark passed eight real WikiText-2 parity checks on CPU. It compared dense with native trigonometric R1 and dense with the existing exact four-parity R2 transfer. Each pair was tested in float32 and float64 on the immutable four-edge fixture and the rematerialized sixteen-edge B4 panel. The checks exercised complete signed student-input VJPs, weighted Huber and the native detached teacher path. The remote operator received the frozen GPU package. GPU efficiency and whole-step timing remain unmeasured by this workstream.

| Kernel | Dtype | Maximum pair value discrepancy across both roles | Maximum signed raw student VJP discrepancy | Maximum weighted Huber raw student VJP discrepancy |
| --- | --- | ---: | ---: | ---: |
| R1 | float64 | 4.45e−16 | 6.51e−19 | 1.25e−20 |
| R2 | float64 | 6.67e−16 | 1.74e−18 | 1.78e−20 |
| R1 | float32 | 2.99e−7 | 4.66e−10 | 8.96e−12 |
| R2 | float32 | 5.37e−7 | 1.87e−9 | 4.60e−11 |

The local invocation pinned one logical CPU and ended with exit 0 after 40.331 s. The raw record splits import, model/source loading and tokenization, tap extraction and parity. CUDA remained uninitialized. Optimizer attempts, applied updates, new trajectories, development scores and physical shots were all zero. A separate wrong-source negative control exited 1 before imports and retained its zero-update failure receipt. The earlier draft run with both panels rematerialized also passed. The final run uses the exact published four-row tap array.

## Identities and custody

- Portable source e0f2957dc847d9b10eeb2c86073eb4d837e24383. Runner SHA-256 5bd95e91a38e798fb39dbe5a1f3650358b4ba606e5e099e5fdb4f21ecb33f50b. Fixture SHA-256 508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7. [Replay and GPU bounds](README.md)
- Native source de70cf1dd6c0f57ef59455a8eefe5c493c5d722e. Seven input members from cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef. Raw records retain actual source file digests, native teacher and initialization hashes, ordered fit windows, runtime and command.
- Final CPU result SHA-256 85829bef225e9aa4386bd2da5f8a230dda40a4035f76036394312b9dbe68cf27. Environment SHA-256 37642aa87f494b5a976d585e1c95f0ac921f86346c65a4f1c9ab78af7b56be16. Events SHA-256 4e96d9e184a4e7d47f130ccc431736449a7fb718983c4d9e3b27581756f86520. [CPU result](../../../artifacts/eff-lm-01-cpu-dry-r2/result.json)
- Expected native-source rejection SHA-256 d683292501d0bdf30bce56692f009faf9d786b3e42d6e6c0e67feaf788fdbba2. [Preserved rejection](../../../artifacts/eff-lm-01-reject-native-pin/result.json)

The portable package uses only benchmark.py, the adjacent fixture, and the pinned native checkout. The two candidate paths are the existing eager Torch implementations. The measured CPU checks did not test optional grouped R1, MPS, TF32, AMP CUDA timings or actual parameter updates. The separate remote EFF-LM-01-R1 package captures actual selected GPU, allocated/reserved memory, direct event and wall clocks, all setup time, and fifteen bounded disposable updates against a fixed initialized model and native training tape.
