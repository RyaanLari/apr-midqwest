# New paired student seeds on the original cold W2-LU1 fitting tape

Eight new pilot masters and a disjoint, ordered reserve of 72 confirmation masters are frozen. Every pair compares the original ordinary-KD objective with the registered row-L2 auxiliary at λ=.025. Both arms at each seed start from the same student parameters and stochastic state. Every seed uses the **same original WikiText-2 fitting examples in the same order**. This design estimates variation across initializations conditional on the fixed training tape and development articles. Confirmation remains subject to the separately registered blinded precision and cost decision. [JSON roster](roster.json) · [Exact-decimal TSV](roster.tsv) · [Frozen two-arm definition](ARM_DEFINITION.md)

| Pilot pair | Master seed | First arm | Native student tensor SHA-256 prefix |
|---:|---:|---|---|
| 1 | 1109163036 | Row-L2 R1 | ffe782cd6c9e |
| 2 | 1459189960 | Ordinary KD | 439841c1355c |
| 3 | 727107642 | Ordinary KD | 7e04dc90fe4f |
| 4 | 316038080 | Row-L2 R1 | 30adcb18d96b |
| 5 | 2099614974 | Row-L2 R1 | 741ee515f7f2 |
| 6 | 1804123049 | Ordinary KD | eeb1a6109789 |
| 7 | 1033900495 | Row-L2 R1 | 0e33cc5311a2 |
| 8 | 952968632 | Ordinary KD | f1e7d5363538 |

**Seed generation.** The preregistered SHA-256 domains partitioned by study, stage, index and role fixed the complete roster before any new endpoint. The inventory at campaign commit `be1250509b02b79f1d21a034894c0be0c0071747` screened 1,732 tracked files containing 20,825,859 bytes. It conservatively excluded 500 unique positive integer IDs from seed fields, seed-labeled record lines and the explicit 209837/209849 reservations. Some of these 500 are accompanying counts or unrelated study IDs. All 80 masters passed on their first draw, are mutually distinct, and are absent from the published inventory. All 160 derived initialization/dropout streams are distinct, including their low 32-bit projections. SHA pseudorandom draws cannot certify against undeclared use outside the campaign's available enrollment records. [Registration](PROTOCOL.md) · [Prior-enrollment sources and reservations](prior_seeds.json)

Arm order is exactly balanced within each consecutive two-pair block, including at a shorter even confirmation prefix. The experimental and ordinary arms go first four times each in the pilot and 36 times each across the full confirmation reserve. The canonical roster SHA-256 is `fa50b06b4be86bf9bf4c20eed977b28d04570f109c01a4e82e8ecc1a2786cc18`. Complete JSON and TSV file digests are respectively `a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0` and `512e0695741bc8704c21dff2607dd3ead61b40688ea8e5252ec24b73747793fb`. Native stochastic seeds are unsigned 64-bit integers, so their exact decimal representation must survive transport. [Generator and loader](roster.py)

**Fixed data and causal correspondence.** I retokenized the 256 released fitting articles from their pinned SHA and ran the original native scheduler with its original data seed 209837. The 127 B4s visit 12 articles in 508 physical windows and own exactly 32,976 different next-token targets. All 127 native batch digests and all 127 sparse first-window semantic digests matched the previously retained original tape witness. Step 112 owns three eligible pair occurrences. Each other step owns four, giving 507 occurrences. Both arms retain the original ordinary labels and outputs. The auxiliary uses the original filtered occurrences with the same repeated first edge and detached teacher. The original 28 development articles and 118,080 owners are fixed by their earlier registry. The extra public panel and reserved seed 209849 remain outside this protocol. [Per-window IDs and pair coordinates](tape.json)

The native ordered window tape digest is `c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513`. The full explanatory tape JSON has file SHA-256 `c3050b6a7bcb9aef5387f56fedc25e0561d389dd810d3af120955e19d2751e84`. The new master seed must never be substituted into the batch-order or input window planner.

**Actual actor construction.** Native `seed_for("BASE-002-D1", m, "initialization")` seeds the CPU GPT-2 constructor inside its original forked RNG scope. The constructor returns to its caller's previous CPU RNG and then transfers the actor to the requested device. The native training path sets its paired `dropout` generator after construction and builds the same ordinary AdamW and scaler per branch. The registered transformer has zero dropout. I used the signed native CPU initializer to create the eight pilot actors serially. All eight native model tensor digests and post-reset CPU RNG digests were distinct. A second construction of pair 1 after perturbing the caller's generator reproduced both digests. Each actor had a tied embedding/output matrix and 30,339,456 unique FP32 parameter elements in 76 tensors. No student forward, teacher checkpoint load, optimizer construction, training update or development evaluation was used. No confirmation actor was materialized. The exact configuration constructor used authenticated public vocabulary/BOS/EOS metadata in place of loading a teacher. [Eight actual initial fingerprints](initialization.json) · [Native proof and replay](prove.py)

Native hashing iterates sorted `state_dict` names and hashes each name, NumPy dtype string, shape, newline and contiguous raw tensor bytes, including the tied names emitted by that dictionary. The CPU check used PyTorch 2.7.1+cu118 and Transformers 4.51.3. Device-side branch starts must still match each other and are checked against this file when the pinned constructor and stack agree. The actual device RNG is measured in the device environment. CPU-only test fixtures verify that swapped optimizer parameter order, altered moment values, model hashes, AMP state and either generator's state are detected. [Fresh and restored state helper](paired_state.py) · [Negative tests](state_checks.json)

**Reproduction.** From the repository root with an unused output path for each file, the original native source export and registered public artifact directory:

```text
python -B workstreams/tensor_networks/language_small_effect_roster/roster.py --inventory prior-replay.json --roster roster-replay.json
python -B workstreams/tensor_networks/language_small_effect_roster/prove.py tape --native-root NATIVE_DE70CF1 --artifact-root ARTIFACTS --output tape-replay.json
python -B workstreams/tensor_networks/language_small_effect_roster/prove.py initialization --native-root NATIVE_DE70CF1 --artifact-root ARTIFACTS --output initial-replay.json
python -B workstreams/tensor_networks/language_small_effect_roster/check_state.py state-replay.json
```

The roster, authenticated native initializer and locked data tape are preconditions for comparison. They provide no pilot outcome or precision estimate.
