# W2-WARM-R1-SUFFIX measured return

Adding native sparse R1 at λ=4 after the shared ordinary-KD checkpoint increased token-weighted development NLL by **0.021004518 nats per target** versus continuing ordinary KD for the same 127 updates. NLL was higher on all 28 articles. The paired 95% article bootstrap interval was [0.0193998, 0.0226393] and every leave-one-article-out contrast was positive, with range [0.0205571, 0.0214575]. The fixed 26-article sensitivity was +0.021011413 nats over 115,741 targets. The measured direction fails the registered advancement rule. The bootstrap describes variation across articles conditional on one trained seed and the reused cohort.

| Arm | NLL on 118,080 owned targets | PPL | Physical fit attempts / applied | Whole arm wall, s |
|---|---:|---:|---:|---:|
| Warm ordinary KD | 7.414048886 | 1,659.1304 | 127 / 127 | 56.927 |
| Warm sparse R1, λ=4 | 7.435053405 | 1,694.3482 | 127 / 127 | 57.482 |

The ordinary continuation reduced NLL by 0.860403260 nats versus its already-sealed step-127 value of 8.274452146 on the same evaluation owners. No new scoring ran at step 127. Both warm arms started from that same checkpoint and trained on 32,779 more targets, reaching 65,755 cumulative per arm. This paired endpoint isolates introducing strong sparse R1 under the fixed suffix, conditional on the one shared warm start.

The CPU verifier checked all 74 native files, including both live restore attestations, both earlier exact first-step receipts, 254 charged and applied updates, zero verified AMP skips, 504 ordered treatment edges, and all 56 native article sidecars. At global step 164 the signed first B1 has one eligible predictor and no relation pair, so that treatment update contains only the native base loss and applies to the same 256 targets. Maximum residual when reconstructing the complete objective was 3.255e−7 for ordinary KD and 2.384e−7 for R1. The restore digests matched across model, 76 AdamW states, AMP and both generators. The shared restore digest is `01558f3b1836f3c0583daf8c459010346946fcdda529b3d9664273675c4d3ef4`.

The same RTX 4070 Laptop process exited 0 and left no active job processes. Whole outer wall was 130.312 s and native wall 128.672 s. The CPU4 feeder and observer reported no competing CPU load. Summed synchronized optimizer work was 43.647 s for ordinary KD and 43.936 s for sparse R1. Summed synchronized article scoring was 5.347 s and 5.556 s. Peak PyTorch allocated bytes during fitting were 1,074,464,256 and 1,075,186,688. Peak reserved bytes were 1,178,599,424 and 1,256,194,048. The preceding shared prefix was trained once and neither branch refit it.

The original and both final checkpoints remain on the peer. The local replay verified the runtime attestation and recorded checkpoint digests. It did not receive or deserialize any of the checkpoint binaries. The two declared final file digests are `46f1ef10cb19eab5a3a0891d99baf3a5c81c329bf6f0e4f064d55f7babcf6a98` and `8ac6df87de3a52b754d481e2308ecbd5d07acdd314c9fc30801af3dddd6e37ab`, each 364,172,187 bytes.

## Raw replay

The immutable byte index and ZIP are at `ad1ea402164e3f173fa5996db9108fa203407b22:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/`. The role accession is `artifacts/w2-warm-suffix-verified-return-r1`. The first and repeated full replays produced identical output SHA-256 `b134a8d5dc3043f91687dd9293043a3b1c20c80976cab77a6dc87f214b41ef3b`. The JSON retains the complete per-article/PPL/leave-one-out tables and both percentile intervals. [Original evidence bindings](EVIDENCE.json)

~~~powershell
& $py -s -B -X utf8 workstreams/experiments/language_warm_suffix/analysis/audit.py --native-zip $nativeZip --native-index $nativeIndex --zip-sha256 783fe36055827c3ed5cc625dd0d09f27bd11ef40b4c809851ce9feb275cfe225 --index-sha256 f941c2092240345fe5976355cd56f4fe63df3fcf163422dccd6fafd433d7f44e --output $freshAuditPath
~~~
