# W2-MINILM1 CPU integration receipt

The frozen MiniLM runner and adapter at e6d98d32f2e3e7d141fc1c3074fea2241412e7eb passed a real fit-only CPU replay. Both R1 and MiniLM used the same initialized student final-block forward and frozen teacher forward on each of the first four registered B4s. The relation term used the native first physical microbatch of one, and the native dropout rate was zero. The adapter passed all four gradients through the same temporary native semantic hook it uses for complete training steps. The teacher received no gradient. Its fitted coefficient remains a separate measurement on the authorized remote FP16 AMP device.

| Fit batch | λ=4 R1 parameter gradient L2 | Raw MiniLM parameter gradient L2 |
| ---: | ---: | ---: |
| 1 | 0.512726191 | 7.934499635 |
| 2 | 1.221616617 | 7.079478116 |
| 3 | 0.193393020 | 7.404121665 |
| 4 | 0.615897501 | 6.944583933 |

Pooled norms were 1.473759104 and 14.701141400. The CPU coefficient was 0.10024793750314909, with achieved pooled scaled-MiniLM-to-λ4-R1 norm ratio 0.9999999999999999. The norm counts unique student parameters and treats unused derivatives as zero. The separate CPU objective and reviewer calculations matched. This is a local term-magnitude match across the four fit batches. It does not measure language quality or GPU runtime.

The check completed in 34.12 seconds including imports and data setup, with 9.237 seconds in the four-anchor calibration scope. Exit was zero, and the replay executed zero optimizer updates and zero development scores. CUDA was uninitialized. Before source freeze, a check expecting one B4-sized physical microbatch failed. The final replay uses the actual four B1 microbatches and calibrates only the first, where the native relation is evaluated. Failure and final receipts were both kept.

- CPU return SHA-256 d18789ac6fab91728de25f7911842deca9320fda96cea41cc1a63dfcdf85b1ec. [CPU run](../../../artifacts/w2-minilm1-cpu-dry-r3/cpu-dry.json)
- Fit-only calibration SHA-256 a2644ef182047a26de4e95b2e672d7a4402839a9ddd0b3e6f6c6628204c529d1. [Anchor and gradient details](../../../artifacts/w2-minilm1-cpu-dry-r3/calibration.json)
- Failed microbatch assumption SHA-256 62fad6ddb309a8e47034daea66f0a2a82d2d012fa15c172ac4945c68a5648c08. [Preserved failure](../../../artifacts/w2-minilm1-cpu-dry-r2/cpu-dry.json)
- The actual remote operator uses the unchanged executable pin, same physical adapter and the separate bound authorization gate. [Replay instructions](README.md)
