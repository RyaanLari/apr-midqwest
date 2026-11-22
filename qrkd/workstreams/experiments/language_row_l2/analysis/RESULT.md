# W2-L2-R1 measured return

On seed 209837, sparse R1 with row L2 reduced token-weighted next-token NLL by 0.000140443 nats relative to ordinary KD. NLL was 8.2743117031 and perplexity was 3,921.8223 over 118,080 targets in 28 previously used public validation articles. The result fell short of the registered 0.02-nat criterion for the next comparison. Normalization alone at the same λ=0.025 reduced NLL by 0.000153096 nats relative to native sparse R1.

| Control | Candidate minus control, 28 articles | Fixed 26-article contrast | Paired article bootstrap 95% interval on 28 articles |
|---|---:|---:|---:|
| Ordinary KD | −0.000140443 | −0.000132876 | [−0.000296037, −0.000009936] |
| Native sparse R1 λ=0.025 | −0.000153096 | −0.000145291 | [−0.000311677, −0.000020189] |
| Native sparse R1 λ=4 | −0.055772563 | −0.055671883 | [−0.059610782, −0.052583161] |
| All-window R1 λ=4 | −0.023023694 | −0.022980067 | [−0.024704975, −0.021391343] |
| Recovered causal MiniLM | −0.034708232 | −0.034708226 | [−0.035996478, −0.033537392] |

The primary contrast was negative on 21 articles and positive on seven. All pooled leave-one-out primary contrasts were negative, ranging from −0.000192834 to −0.000111589. Its 95% percentile interval describes article resampling conditional on the one trained seed and reused development cohort. The three larger effects use contextual comparators with different initial strengths or relation support.

The four fitting-only GPU anchors covered 1,087 targets and yielded a median weighted relation/base norm ratio of 0.0517953525. CPU median was 0.0518075662. All 127 physical fit attempts applied, with zero AMP skips, 32,976 retained fit targets and 507 sparse ordered relation occurrences. The largest reconstructed objective discrepancy was 7.21e−7. The real RTX 4070 Laptop process exited 0 after 76.578 seconds outer wall, including 4.926 seconds synchronized calibration, 42.960 seconds summed fit steps and 5.387 seconds summed scoring. Fit-step median was 0.33235 s. Peak PyTorch allocated and reserved bytes were 1,072,635,904 and 1,153,433,600. A separately authorized CPU0 fit-only probe overlapped 36.34232 seconds with the GPU process, whose feeder was CPU4.

The CPU-only return replay verified every byte of the 42-member raw ZIP at `5f3d8d31483eb36e3f1487450f6a8ef6c82acb47`. The outer supervisor recorded exit, PID custody and elapsed time. Its terminal status is supplied by the gate-bound native budget and status journal. The 364,171,803-byte checkpoint remains on the peer under declared SHA-256 `fdecd723f89023168b661aabff531d825aba842b28841f964f9976e4f50640ce`. The local replay did not receive its binary.

The raw accession is `artifacts/w2-l2-r1-verified-return-r1`. The full producer audit `producer-audit.json` has SHA-256 `efad018d6279cdabf11ac183b11187dd6db5ec5504bc68f1efa45780095a19bb`. The verified native ZIP has SHA-256 `a27a55856d3b35e91195e847db1ca9f13fc92cbfb94ec48bf64451602583e659`. [Reduction commands](README.md)
