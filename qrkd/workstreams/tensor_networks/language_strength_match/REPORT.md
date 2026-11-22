# W2-GMATCH-R1 fitting calibration

The first four seed-209837 fitting batches contain 16 consecutive, overlapping windows from a single WikiText-2 training article, `wikitext2:train:row23960`. The four-anchor coefficient measures the initial gradient scale on that article. Every valid ordered edge and its duplicate receives its native weight. A previously measured real CPU anchor shows that expanded coverage changes both magnitude and direction.

| Real CPU first B4, 319 owned targets | Value |
|---|---:|
| Ordinary KD parameter-gradient norm | 5.9196867694 |
| Unweighted sparse R1 parameter-gradient norm | 0.1281816559 |
| Unweighted covered R1 parameter-gradient norm | 0.0681401031 |
| Covered / sparse norm at equal λ | 0.5315901296 |
| Sparse–covered cosine | 0.4848746348 |
| Ordinary–sparse / ordinary–covered cosines | −0.0315280141 / −0.0303918936 |
| Sparse λ equating this one norm with covered λ4 | 2.1263605184 |

This table derives from the authenticated FP32 CPU gradient receipt at `08825b4e234668bffae222dcd12ce63ce75ad521:workstreams/tensor_networks/language_coverage_review/strength.json`. Its SHA-256 is `100017c69f1ed2043aa1c4f8cc4ca34c2396fd4b258c3bc25d800ddbe628c070`. Dividing the two recorded λ4 gradient norms by four yields the unweighted norms above. The experiment owner obtains the four-anchor coefficient from the actual-device calibration. The positive scalar changes the length of each sparse gradient and leaves its direction intact. The eventual contrast estimates the effect of distributing the relation supervision across all four windows at a matched **initial pooled magnitude**. Subsequent training changes model states, gradients and AdamW moments.

## Four-anchor measurement

For each B4 let `G_s` be the full 76-tensor unique student-parameter gradient of the first window’s mean Huber relation. Let `G_c` be the gradient of the sum of all valid per-occurrence Huber terms divided by their combined count. The measured target coefficient is `4 sqrt(sum ||G_c||² / sum ||G_s||²)`. It equates the Euclidean length of the concatenation of the four gradients. The result includes every per-anchor achieved magnitude ratio, all three signed pairwise dot products and cosines against the ordinary gradient, and the ordinary loss and per-window relation data. The three vectors are measured at the same frozen initial parameters without AdamW, an update, or gradient clipping. Nonfinite or null gradients fail the run.

The fitting-only source check retokenized all 256 P1 fitting documents, reconstructed the seed-209837 127-update LU1 tape of 32,976 owned targets, and bound the first 16 windows by input-token hash. The windows start at 0,64,…,960 and contain 128 tokens each. Owned B4 target counts are 319, 256, 256, 256. All 16 windows supply four edge occurrences including duplicate 01, so sparse/covered supports total 16/64 occurrences. Counts within this sequence are dependent. The GPU teacher uses FP16 and the CPU teacher uses FP32. Forward autocast follows the native device, the CUDA backward uses fixed initial AMP scale 65,536 with explicit unscaling, gradients accumulate in FP32 and signed sums use FP64. Device-specific finite precision can change the measured coefficient.

## Checks

* A synthetic four-anchor example with sparse energies [1,4,9,16] and covered energies [4,1,0.5625,36] returned λ=4.708148963941845 and a joint norm ratio of 1.000000000000000. The four individual achieved ratios ranged from 0.5885 to 4.7081. Six malformed, zero or nonfinite probe sets were rejected.
* A signed tensor fixture checked structural zeros and negative inner products. A small trainable 37-token student with raw width 96 and a frozen width-160 teacher exercised the native categorical, KL and R1 terms on four physical rows with edge counts [4,2,3,0]. An independently written relation formula, raw embedding-to-parameter derivatives and full logits on exactly the owned targets reproduced the three pairwise cosines within 1.73×10⁻⁸ and the three squared norms within 1.87×10⁻⁸. Both relation scalar residuals were below 2.80×10⁻⁹. The tests ran using one CPU thread on logical CPU6 with PyTorch 2.7.1+cu118. CUDA remained uninitialized.
* The calibrator checks the complete student initialization digest before and after the four probes and checks the frozen teacher digest, model positioning and dtype, teacher gradient detachment, student .grad buffers, masks, ordered token keys, edge occurrence lists and seed. Every completed anchor can be persisted before the next. A partial run yields no training coefficient.

## Reproduction

The fitting formula was frozen at `70873c4e7d9af05ba2fdafa2c735db148dd22c13` after the original coverage outcome was known. The reusable actor API is `calibrate_loaded` in `calibration.py` at `57c5f4d2fb79903f8d24b22d64e7ad36cf69c6a6`; source SHA-256 `92ca32824768244d2860e6af52c583d344449c4b1c2e367518f5d3eb6d05e56f`. Its first four batches must match the frozen roster. It preserves the caller’s RNG and parameters. The standalone wrapper is `2ed8f13:workstreams/tensor_networks/language_strength_match/run.py`, SHA-256 `cc32afbd551602798fc33126d4d420524e50085950e403b4f34a6453f2b510bc`. The derivative check ran from `9be0003`. Supply the authentic native source snapshot `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e` and the checkpoint/fit archives from `cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef`. Input-only mode never opens a development payload or materializes a GPT-2 model.

From this workstream directory, `NATIVE` denotes the unpacked native snapshot and `INPUT` contains `proto001-wikitext-articles-v2/` and `spec002-gpt2-checkpoint-20261122T050508Z/`. Supply the path in place of each label and choose fresh output paths.

```text
python -s -B -X utf8 run.py --native-root NATIVE --input-root INPUT --output tape-replay --verify-inputs-only --cpu-core 6
python -s -B -X utf8 check.py --native-root NATIVE --one-anchor ../language_coverage_review/strength.json --output checks-replay.json
python -s -B -X utf8 run.py --native-root NATIVE --input-root INPUT --output remote-four-anchors --device cpu
```

On a released CUDA worker the experiments owner can pass `--device cuda` or call the loaded-actor entry point. The calibrated four-anchor coefficient, any training endpoint and any evidence of downstream benefit are outside this local check.

Committed canonical LF SHA-256 values are `4c8e21120b57fd779764e0361499dcb83f4908c9f03055dc1b0f7fc28a03bffd` for `input_replay/inputs.json` and `886946e20df9e682160571e90711803a73eba03e09dc3d0452b7268fc0552943` for `checks.json`. Their original Windows CRLF output SHA-256 values were `736036e8c6fa8f586a920d9b08b72dee1e282ab27d5a262e954c29c9dadda9e3` and `f76e2b192ba83ed5eb0a1e8560f5c871cdae212968e85d72f785a0e406f37794`. Only newline encoding differs. Native tensor-network worker thread `01a20188-ec3f-7161-b572-9759c91b1095` produced this packet.
