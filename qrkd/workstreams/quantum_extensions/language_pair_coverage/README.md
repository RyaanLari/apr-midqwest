# How much of the 209837 training tape receives R1 supervision?

**Applying the same R1 graph to every eligible window adds 1,523 distinct predictor rows and 1,523 pair occurrences.** The 127-update WikiText-2 tape contains 508 physical windows from 12 articles. The native first-window rule reaches every article, but within each article it always selects the same one of four window ordinals modulo four. Applying the graph to all four windows removes this periodic omission. The census measured identities and masks. The added rows' loss values, gradient directions and effects on language learning remain unmeasured. [Counts](counts.json) · [Within-article check](phase.json)

| Fit-tape quantity, per role | Native first physical B1 | Every eligible physical B1 |
| --- | ---: | ---: |
| Windows that receive a relation | 127 | 508 |
| Distinct predictor rows incident to an edge | 507 | 2,030 |
| Share of the 32,976 owned predictor rows | 1.537% | 6.156% |
| Ordered edge occurrences | 507 | 2,030 |
| Distinct semantic edges | 380 | 1,522 |
| Extra occurrences of a repeated edge | 127 | 508 |
| Distinct articles receiving a relation | 12 | 12 |
| Occupied article × within-article ordinal modulo 4 cells | 12 of 48 | 48 of 48 |

The study uses the same 32,976 CE/KD targets in both configurations. The distinct-row and occurrence totals happen to coincide because this tape has only three- and four-anchor windows. The four-anchor graph has weighted degrees (2,3,2,1), and the three-anchor graph has degrees (2,3,1). A pair is an occurrence even when it repeats an earlier edge. Distinct predictor rows count (article, predictor offset) once. Other context positions can influence these selected hidden states through causal attention. The table measures direct supervision at final hidden rows. [Per-window ledger](windows.jsonl)

## Sampling and masks

The signed native implementation shuffles articles then traverses consecutive stride-64 windows inside each article. It runs the auxiliary loss on physical slot 0 of the logical B4. All four physical B1 microbatches run the frozen teacher, live student and full-vocabulary base objective. Slot 0 contains 8,406 owned predictors, followed by 8,299, 8,221 and 8,050 in the other slots. The slots contribute 507, 508, 508 and 507 relation occurrences if enabled. All 65,024 input-position visits are unpadded. In those visits, 31,540 candidate predictors are masked duplicate left context, 508 terminal positions have no within-window target, and 32,976 predictors own their next tokens exactly once. The verifier checked every selected endpoint against the row, offset, ownership and adjacency bounds. [Verifier](audit.py) · [Native source hashes](counts.json)

Each article contributes a contiguous run of windows, so slot 0 hits one ordinal phase every four windows. The per-article share of all possible edge occurrences supplied by the native rule ranges from 21.74% to 30.77% (median 24.91%). Its distribution by article differs from the all-window distribution by 0.0202 in total variation. Differences are small by full-article position quartile (0.0148 for unique anchors) and within-window predictor offset (0.0259). Conditioning jointly on article and ordinal phase yields a much larger 0.75025. Slot 0 also contains six of the twelve initial windows. Article starts thus comprise 4.72% of native relation windows and 2.36% of the eligible set. These are exact imbalances on one tape. They do not establish a systematic topic or semantic bias across seeds. The full article phase counts and all 508 per-window identities are available for independent inspection. [Article phase counts](phase.json) · [Ledger](windows.jsonl)

Both graphs still favor a few local offsets. On a standard 64-owned-target continuation window of length 128, the four selected predictor positions are 63, 84, 105 and 126. The graph has two copies of its first adjacent edge. Edges spanning 21 predictor offsets account for 472/507 native and 1,944/2,030 all-window occurrences. Of 127 B4 steps, 121 have all four windows from one article. Additional windows therefore broaden positional support much more directly than article diversity within an update. No cross-window or cross-article edge is introduced. [Offset and distance distributions](counts.json)

## Prespecified single change and weighting

For each physical window, use the same native owned-predictor selector (at most four positions), the same ordered graph (0,1),(1,2),(0,1),(2,3) with missing endpoints dropped, and the identical native scale-one exact R1. Each role reduces its own final-LN hidden rows to 32 consecutive bin means, divides by √32, and sums every fourth bin onto each of the four wires (bins q, q+4, …, q+28 feed wire q). For wire differences d the score is ∏cos²(dq/2). Match semantic edges across roles, detach the teacher and backpropagate through the student. CE and temperature-2 KD retain equal weights and the common logical-batch owned-token denominator.

Let mᵣ be a window's pair-occurrence count, M=Σᵣmᵣ, and Lᵣ the mean delta-one Huber discrepancy over its occurrences. Each optimizer step receives λΣᵣmᵣLᵣ/M. An implementation can precompute M from masks, then add λ(mᵣ/M)Lᵣ to each microbatch's base loss immediately before backward. Each occurrence receives λ/M. With M=0, skip the auxiliary term. This preserves the scalar loss and student gradient of the combined occurrence mean while allowing microbatch graph release. Here 125 steps have M=16. Step 19 has row counts (4,4,4,3) and step 112 has (3,4,4,4), giving M=15. An unweighted average of row means would overweight the short row. The protocol averages the actual graph within each logical update. A mean over the whole tape, a uniform article objective or a mean over all possible token pairs would each use different weights. [Short-step identities](phase.json)

Using every row evaluates this finite-batch target exactly. If one row were sampled with positive probability πᵣ conditional on the batch, (mᵣ/M)Lᵣ/πᵣ would instead be an unbiased estimate of that same mean and its gradient, for fixed model state. With πᵣ=mᵣ/M on eligible rows, Lᵣ itself is unbiased. Uniform sampling of the four physical slots requires the factor 4mᵣ/M. The deterministic first-slot rule has zero inclusion probability for the other three slots on this tape and cannot give a design-unbiased estimator of their losses without assumptions. The full graph can reduce sampling variability relative to randomly selecting a single row. The actual change in gradient magnitude, direction or variance along optimization requires real activations. The exact-rational unequal-support fixture reproduced the combined loss 7/128 and derivative 7/64 by weighting rows. Simple averaging returned 73/1536 and 73/768. [Weighting check](audit.py)

## Cost and decision

Across the tape, a streaming all-window implementation adds 381 physical relation calls. Projecting the extra 1,523 student and teacher rows reads 1,754,496 hidden scalars across widths 384 and 768. Scoring every added occurrence requires 12,184 additional cosine factors across both roles, or 9,136 if repeated edges within a window are reused with their loss multiplicity. CE/KD, optimizer updates and transformer-forward counts stay at their native values. The arithmetic and the auxiliary contribution to the existing student backward increase.

The signed RTX 4070 Laptop timing gave **2.258 ms** for an isolated four-pair student VJP and **1.727 ms** for a single vectorized 16-pair VJP on a separate panel. Pricing each extra serial B1 at the four-pair timer gives **0.860 s over 127 updates** for that isolated student component only. It assumes the same effective per-call cost, including for the one added short row. Two measured native complete R1 steps with 319 owned tokens took 457.6 and 475.8 ms. Repeating those fixture times 127 times would give 58.1–60.4 s before changing coverage. Both calculations are scenarios. The standalone timer excludes teacher scores, matched Huber and model backpropagation. The longer panel uses a different batching boundary and host scheduling affects wall time. Per-step owned target counts on the actual tape vary. Full all-window wall time and peak memory need a same-device measurement. [Signed timing inputs and forecasts](counts.json)

A bounded paired learning test can isolate this factor by fixing seed, step order, base losses, coefficient (e.g. the pre-existing λ=4 comparison), optimizer and device. Count 127 vs 508 relation calls and retain combined pair denominators, microbatch loss/gradient parity and wall/peak memory with checkpoint receipts. The original first-slot λ=4 and a new all-window λ=4 then differ only in relation coverage and the resulting per-occurrence weight. Any learning conclusion would apply to that schedule and dose. This packet supplies the fit design and cost inputs for the coordinator's decision. [Prespecified diagnostic](PROTOCOL.md)

## Replay and custody

The native source is `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e`. Diagnostic code was committed at `f11ebdad37216716f34ebd94dc33d0aaee9d147d` before tokenization and counting. All 127 native per-step tape, occurrence and relation hashes match the signed witness at `7dd2a886b49a86a84fb9e85192890e6cdd91c1a7`. The fit tape SHA-256 is `c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513`. The new ordered per-slot relation hash list digest is `e5f115bfaaaef3ff2c19e6e3b2677aeb27b4b9a9fa358859c10bec7987b3a36b`. IDs and offsets in the ledger contain no token text. The phase refinement was calculated from that frozen ledger after the principal counts. Zero model calls and zero development accesses were needed.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$dir = 'workstreams/quantum_extensions/language_pair_coverage'
& $py -s -B -X utf8 "$dir/audit.py" --canonical C:/Users/Ryaan/Desktop/qrkd --out $dir
& $py -s -B -X utf8 "$dir/phase.py" $dir
```
