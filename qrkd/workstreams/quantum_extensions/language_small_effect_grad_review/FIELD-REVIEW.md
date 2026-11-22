# WikiText-2 fitting-gradient replay

**Independent verdict, 22 November 2026.** The registered row-normalized R1 auxiliary loss contributed a finite nonzero student gradient on every one of 24 fitting replays. Its median contribution to the gradient and to the next rounded AdamW displacement fell between initialization and update 127 in both seeds, after training under either objective. The magnitudes differed across seeds and batches. [24 measurements and source hashes](FIELD.json)

Each entry below is the median over the same four fitting batches, numbered 1, 43, 85 and 127. The gradient ratio is the norm of the isolated coefficient-weighted R1 gradient divided by the ordinary CE+KD gradient norm. The update ratio is the norm of the difference of the two hypothetical AdamW displacements divided by the norm of the ordinary displacement. The counterfactuals used each state's authentic FP32 parameters, moments and step counter. No live update occurred.

| Pilot seed | Student state | Auxiliary / ordinary gradient | Signed gradient cosine | Relative AdamW displacement change |
|---|---|---:|---:|---:|
| 1109163036 | Initialization | 0.008489 | +0.00645 | 0.064170 |
| 1109163036 | After ordinary KD | 0.0001337 | +0.01360 | 0.0002533 |
| 1109163036 | After row-L2 R1 | 0.0001380 | +0.01377 | 0.0002525 |
| 1459189960 | Initialization | 0.050858 | −0.00223 | 0.158536 |
| 1459189960 | After ordinary KD | 0.0001553 | +0.00702 | 0.0001751 |
| 1459189960 | After row-L2 R1 | 0.0005501 | +0.00326 | 0.0002023 |

The isolated gradient ratio decreased in 14 of the 16 endpoint comparisons with the same seed and batch at initialization. The two increases both occurred on batch 127 for seed 1109163036, from 0.00948 at initialization to 0.01433 and 0.01220 at the two trained states. The rounded next-step influence decreased in all 16 comparisons. Overall, signed ordinary–auxiliary gradient cosine ranged from −0.05929 to +0.06764. The six states share two initial seeds and a fixed tape. These 24 measurements give a descriptive mechanism check for the specified states and inputs. [Native cell statistics](FIELD.json)

## Numerical resolution

All 76 named tensors were connected to both complete native losses and to the isolated R1 term. Each cell had 10,713,610–10,729,727 coordinates with a representably nonzero isolated R1 gradient out of 30,339,456 unique trainable coordinates. FP16 autocast used an actual loss scale of 65,536. All scaled and unscaled full gradients and all unscaled isolated gradients were finite. No overflow skip occurred.

The norm of the difference between the directly evaluated combined gradient and the sum of the independently measured ordinary and auxiliary gradients ranged from 0.0000801 to 0.0003556 times the ordinary norm. Relative to the *isolated auxiliary gradient*, this residual had medians of 0.00712 at initialization, 1.126 at the ordinary-KD endpoints and 1.125 at the R1 endpoints. The directly measured native combined gradient therefore matters for estimating small update changes. Counting exact zeros or rounded equalities cannot identify underflow as their cause. Original dense derivative arrays and optimizer moments stayed on the device host. Independent reconstruction checked the reported FP64 norm, dot-product and count identities over 39 disjoint module groups, six block subtotals and the full model. The native source applied PyTorch AdamW to disposable clones. The signed CPU reference independently verified its equations and rounding on synthetic parameters. [Frozen source review](SOURCE-REVIEW.json)

## Custody and cost

The return contained 43 authentic members from commit `4e070daa0ef220940025621ee5d0f8a148c52d7a`. The independent receiver verified every member's length and SHA-256, all 24 ordered journal entries and six state receipts, four recovered checkpoint identities, the tied output and input embedding, two exact seed streams, and the original B4 ownership and B1 graph. The signed source rehashed each original checkpoint binary before loading and after use. Both objectives used the same frozen teacher, dropout state and four windows of owned targets for ordinary CE+KD. The auxiliary used the four registered edges in the first window. This replay covered 6,522 paired owned positions, 13,044 physical route target presentations and 96 auxiliary edge occurrences. It used zero development outputs. [Receipt verifier](receive.py)

The RTX 4070 Laptop Job took **53.125 s** externally, including 49.906 s inside the native diagnostic and 21.283 s across the synchronized paired measurements. Native PID 23120 ran on logical CPU 4. The Job exited with code 0 and drained completely. Peak PyTorch device memory was 2,162,304,000 bytes allocated and 2,418,016,256 bytes reserved. Peak Windows Job committed memory was 4,884,295,680 bytes. This clock includes checkpoint authentication, native backpropagation and cloned AdamW, so it applies to this diagnostic. [Native job records](FIELD.json)

From the repository root, run `python -s -B workstreams/quantum_extensions/language_small_effect_grad_review/receive.py` to reconstruct the complete receipt. The fitting-only measurements support the finite-state attenuation finding. They supply no estimate of predictive performance or the response to a different auxiliary coefficient.
