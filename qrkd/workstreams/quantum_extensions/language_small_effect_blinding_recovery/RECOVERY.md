# P8 masked receiver recovery

On 2026-11-22, CPU2 identified the first failing predicate in the original P8 receiver. It compared two valid binary64 reductions for exact equality. The first official masked closure is preserved at `31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734:handoff/language-small-effect-v1/peer/audit/MASKED-CLOSURE.json`, SHA-256 `0b4b3a0be6b43490c9c6a60491e93b31f97ed00cf2450033d42a006838325561`. The structural diagnosis appears at `4eedbf6fa6c69ff11376135faa5a4ef08a0af784:handoff/language-small-effect-v1/peer/device/RECEIVER-SOURCE-NOTE.md`. The initial terminal records eight paired seeds, 16 arms, 2,032 applied updates and 938.468 seconds of physical job time. This correction concerns authenticated archive readback.

## Numeric and identity contract

The scorer validates a nonnegative finite loss for each owned token and applies `math.fsum` to all token losses for the article. It independently applies `math.fsum` inside each window and then to the rounded window subtotals for the redundant document field. Correct round-to-nearest at an intermediate window can change the final result by one representable binary64 step. For example, the window containing 1 and 2⁻⁵³ rounds to 1. A second window containing 2⁻⁵³ makes the exact flat total the next float above 1. Both sums and both directions of the discrepancy have reproducible witnesses. See native source `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e`, files `src/qrkd/{language_eval.py,comparative_language_train.py}`.

The corrected receiver checks both scalars with the original finite, nonnegative predicate. Their values must agree exactly or be immediately adjacent according to `math.nextafter(flat, grouped) == grouped`. This is a deliberately narrow reconciliation. A gap spanning two representable steps still fails even across a power of two where absolute spacings differ. The article numerator remains the unmodified binary64 flat token sum, imported exactly as a rational before dispersion calculation. The check applies identically to every article and both arms. The roster, 118,080 owners, 28 articles, training receipts, sidecar SHA-256 checks, 65 count thresholds, budget, escrow and 22-field variance-only export use the existing code and data.

## Pin migration and replay

`source-pins.json` binds the original and amended five-file receiver bundles. The original bundle hash is `6cf6853540582f4736db7848324bb4fdd8c5376a1e36666ed6d052a8e4970122`; the amended digest is `394f7f281f9ac2d6596face2b1fbf30c56d9627a4fe916e7aaea8ec11492c728`. Only `blind.py` changes. Its new SHA-256 is `9fa247c0730279a29c36fbbc71df3fdb90acb58e76b8242b765c9ebe169ba2e9`. A sealed recovery must report the new aggregate, retain the original negative receipt, write a separate immutable closure path and use an independently bound egress/decision gate. The original training gate, journals, checkpoints, sidecars, externally observed whole-job charge and physical process receipt are the source for the read-only CPU2 replay.

Reproduce the masked engineering tests from the repository root with the following commands.

```powershell
python -B -X utf8 workstreams/quantum_extensions/language_small_effect_blinding_recovery/check_rounding.py
python -B -X utf8 workstreams/quantum_extensions/language_small_effect_blinding/test_receive.py
```

The archived W2-LU1 check covers 84 previously released article records. Two exhibit the adjacent-float discrepancy. The repaired and original receivers give the identical exact rational estimate when supplied the same flat totals and equal redundant fields. The repaired receiver accepts both directions on native-shaped fixtures. It rejects a two-neighbor discrepancy, a negative subtotal, infinity and NaN. The synthetic 16-arm transport run exercises 448 sidecars and the full 2,032-update journal. `engineering-replay.json` records both runs. This author accessed only the failing predicate, earlier released control data and synthetic fixtures before rerunning the receiver. The original P8 private scores stay on the escrow host.
