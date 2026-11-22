# W2-MINILM1 recovery return check

The producer-side CPU verifier at `9ecedd86c2c5a5841e5c6ce1f9832ba13f9747ad` passed the native return from `60247d2890fbd111804587aaef48964ec46e4a77`. It matched all 42 members of the native recovery archive to the per-file byte and SHA-256 manifest, then checked the fit tape, each AMP transition and application, development owner counts, and the two closed process clocks. The run used the real RTX 4070 Laptop on the authorized peer. This check ran no model or optimizer.

| Work counted | Original | Recovery | Combined |
|---|---:|---:|---:|
| Physical fit attempts | 46 | 96 | 142 |
| Physical optimizer applications | 45 | 95 | 140 |
| Physical training target presentations | 11,979 | 24,867 | 36,846 |
| Outer supervisor elapsed, seconds | 31.343 | 64.391 | 95.734 |
| Native journal elapsed, seconds | 28.719 | 63.532 | 92.251 |

Recovery restored the signed step-32 receipt and reconstructed the traces for 13 previously applied updates using 3,358 repeated target presentations. At logical update 46, the native AMP scale fell from 65,536 to 32,768 with no Adam callback. The recovery preserved student and Adam digests and restored RNG at that cursor. The next attempt used the same 256 targets and applied exactly once at scale 32,768. There is no measured original post-failure scale. The original source and failure receipt identify a skipped update by control flow.

The original same-device four-anchor calibration gave a fixed coefficient of 0.10037147926393204. Its receipt and the detached teacher tensor digest `50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8` were bound by the original run identity, and the recovery performed zero additional calibration anchors. The terminal lineage has exactly 127 applied scientific updates and 32,976 owned training targets on seed 209837. One scorer pass over the released, M1-disjoint set of 28 official-validation articles had 118,080 owned targets, 981,129.0739481304 summed NLL, 8.30901993519758 token-weighted mean NLL and 4,060.3316449079434 perplexity. The result remains a single-seed development observation with a recorded AMP retry.

The three model and optimizer checkpoint binaries are held on the peer. Their original step-32, reconstructed step-45 and final step-127 declared SHA-256 digests begin `25a78531`, `30e1183c` and `f1b8752b`. This local replay validated the associated receipts and did not have those binaries available for hashing. The original failed process had no saved step-45 checkpoint.

The local raw accession is `artifacts/w2-minilm1-verified-return-r1`. Its `producer-audit.json` has SHA-256 `30f63befb347741326caecd45908571a1f3f84879056e27200eadb8e9331622c` and `native-recovery.zip` has SHA-256 `16544a4c81e49ecc56b4d48e436d28c965e75a7a78b210e6ec07a9213905ff91`. [Verifier and replay instructions](README.md)
