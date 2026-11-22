# Conditional Gaussian control for the WikiText-2 small-effect study

`row_l2_sparse_r1_gaussian` is the single preregistered classical foil. It is dormant pending a completed, independently reviewed confirmation whose upper endpoint of the two-sided 95% paired interval is strictly negative and whose mean row-L2 R1-minus-KD effect is at most −0.0013292435495019404 nats per owned token. A separate verified GPU allocation is required. A qualifying confirmation uses the first eight prespecified confirmation seeds, in roster order, and reuses the two completed confirmation controls for each seed. The pilot provides no foil eligibility data. The registration is pinned at `e867ee19ceec008059b6c49e29cc1ef7008012e5:handoff/language-small-effect-v1/REGISTRATION.json`.

## Adapter for experiments

Import [adapter.py](adapter.py) as a standalone module. Its `bind` function returns a native-signature actor and a receipt.

```python
actor, receipt = adapter.bind(
    native,
    exact_route_source=historical_binder_path,
    gaussian_source=validated_gaussian_path,
    objective_source=historical_row_l2_objective_path,
    native_route_source=historical_row_l2_route_path,
    roster_source=frozen_confirmation_roster_path,
    planned_pairs=reviewed_frozen_pair_count,
    completed_confirmation_seeds=audited_completed_seeds_in_roster_order,
    mean_effect_nats=reviewed_paired_mean,
    upper95_nats=reviewed_paired_interval_upper_endpoint,
    authorized_outer_seconds=separately_signed_remaining_gpu_cap,
)
```

The outer owner verifies the separately signed inference, prospective frozen count and accepted complete pair receipts before passing arguments. It binds the two authentic completed controls, matched initialization and per-seed RNG, fixed tape, tokenizer, teacher, model, optimizer, AMP, device, development ownership, fresh escrow and actual budget. The adapter checks the frozen roster and exact ordered completion prefix, the two scientific inequalities, and a positive supplied cap. It neither reads outcomes from disk nor grants or spends compute. Source inputs are byte-pinned. The receipt enumerates the first eight eligible seeds, the new arm, the reused control IDs and the source hashes.

Use the authorized seed's native trial identity with family `actor.arm`, slot 0, T=2, β=.5, relation coefficient .025 and scale 1. Pass an empty calibration mapping. The adapter reuses the original serial first-B1 wrapper and untouched native optimizer/backward entry. The internal historical dispatch token is translated within the adapter. The outer receipt and trial retain the Gaussian identity. Keep the original native evaluator for any separately authorized comparison. Source pins live in the adapter and fixture receipt. The historical objective and route can be extracted from `5f3d8d31483eb36e3f1487450f6a8ef6c82acb47` at `handoff/language-minilm-v1/l2-r1-pre/runner/objective.py` and `handoff/language-minilm-v1/l2-r1-pre/gpu/runner/route.py`. The exact roster is `139f918c2803b6510c646f822b76e91fe64e1165` at `workstreams/tensor_networks/language_small_effect_roster/roster.json`. [Prior kernel audit](../language_small_effect_kernel/REPORT.md)

The only numeric replacement is `G(d) = exp(-‖d‖²/4)` on the exact four row-L2 cyclic wire differences. Each role uses its native 32 contiguous bin means and denominator max(row L2, 1e−12). The auxiliary term is the same first physical B1's detached teacher versus live student mean δ=1 Huber, with native ordered occurrences 01,12,01,23 and structural shortening. Native B4 CE and full-vocabulary teacher-to-student KL scaled by T² retain their causal masks, common owned denominator and .5/.5 weights. The outer native .025 factor is applied once.

## Evidence and cost

Three synthetic four-microbatch cases used native hidden widths 384/768 and one, three or four eligible first-row predictors. CE and KD sums were bit-identical to ordinary KD. The live foil's full student parameter gradients agreed with an independent untiled CE/KL plus explicit FP64 Gaussian oracle to at most 1.251×10⁻⁷ relative L2 over 158,976 coordinates. The zero-pair case also matched the ordinary loss and gradient bit-for-bit. The teacher stayed frozen and the toy optimizer observer performed zero updates. Hypothetical release inputs exercised the threshold, full-prefix, source and funding guards, and rejection of a ninth seed, different family or coefficient. The initial fixture used suffixless temporary Python filenames and failed before binding; replay used the proper extensions. No trained weights, CUDA, pilot or confirmation outcomes were accessed. [Fixture](audit.py) · [Result](RESULT.json)

The distinct contingent work is eight new cold Gaussian fits with 1,016 applied updates, 263,808 owned fitting targets and 4,056 ordered relation occurrences per role. It entails 944,640 development targets if the full 28-article panel is scored once per authorized arm. There are zero calibration forwards and zero extra training fits for the two existing controls. Each auxiliary call uses at most four hidden rows and four pair occurrences with four wire differences. Both roles' feature preparation and pair arithmetic, student backward, normal model/vocabulary work, any physical AMP retry, checkpoint I/O and scoring all belong to the separate future meter. Adapter-only CPU tests provide no GPU throughput estimate. Qualification and the budget precede any future invocation. The remaining scientific comparison is downstream and requires the conditional release.

```powershell
python -s -B -X utf8 workstreams/classical_baselines/language_small_effect_foil/audit.py --output <fresh-result.json>
```

The adapter SHA-256 is `9786a4d2f2e11c55c42c55029be1cf75eb1166d962ac859d53122437ac205949`. The result SHA-256 is `b398ebffce96f4c7722d54453e0a3eb9a72f39a5d40de799a3d92183e099ca9b`.
