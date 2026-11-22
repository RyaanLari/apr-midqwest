# Post-lock article tables for W2-SMALL-R1

The custodian runs `compact.py` after the coordinator has fixed either a confirmation count or its infeasibility. The analyst runs `reduce.py` on the checksum-verified compact return. Both entry points read the source-independent, public decision before opening score-containing inputs. The compact files expose all paired directions and must remain escrowed until the decision is fixed. This code performs no new scoring.

## Files the custodian supplies

The lock transport JSON includes the following fields. The coordinator communicates its SHA256 out of band. The `decision_ref` and SHA identify the original immutable signed count/closure file. The code reads that Git blob at the local repository root and verifies the exact integer at `count_path`. Trust in the coordinator's signature and choice of an irrevocably final decision comes from the independent handoff. An interim variance printout cannot authorize execution.

```json
{
  "status": "confirmation_count_locked",
  "confirmation_n": 8,
  "confirmation_seeds": [1398285091, 116040613, 1031927677, 905998773, 763944450, 938032460, 1602427764, 1466639517],
  "roster_sha256": "a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0",
  "decision_ref": "<40-lowercase-hex-commit>:<original decision JSON path>",
  "decision_sha256": "<original raw SHA256>",
  "count_path": ["n"]
}
```

A real count lock must use the exact first n master seed integers in the published confirmation roster. The example illustrates n=8 only. For an infeasibility lock use `"status":"infeasibility_locked"`, count zero and an empty list. Nested count fields work via an array of object keys.

One small peer-local manifest per completed stage contains the following fields. Paths resolve relative to the manifest. Pilot public-status directly carries pairs_completed, arms_completed and its individual pair seals. Confirmation public-status instead carries locked_n, pairs_closed, arms_closed and cohort_commitment_sha256. The latter pins escrow/closing-index.json; every indexed ordinal and paired physical attempt count is matched. The native cohort is a single complete locked prefix. Both routes reconcile total scored targets and attempts with their terminal and validate 127–130 physical attempts per completed arm. Additional replay targets must equal a sum of exactly zero to three owned B4 lengths from the original 127-step tape (195 to 319 targets per retry).

Each completed native chunk covers an ordered, consecutive piece of the locked roster and contains both arms of every listed pair. Each `status` is the native public JSON committing the seed/seal digests. `escrow` is the directory containing `seed-<integer>`. `jobs` covers all physical allocations charged to the declared study stage, including failed/retried Jobs. Use the measured outer seconds field from the supplied unmodified Job receipt. An aggregate study with only a pilot available is labelled accordingly.

```json
{
  "stage": "pilot",
  "chunks": [{"status":"run/public-status.json","status_sha256":"<raw SHA256>","escrow":"run/escrow"}],
  "jobs": [{"allocation_id":"<unique peer/Job identifier>","outer":"run/outer.json",
            "outer_sha256":"<raw SHA256>","seconds_path":["<native outer wall-seconds key>"]}]
}
```

Transport amounts recursively preserve original JSON binary64 NLL sums via Python round-trip serialization. The compact schema contains stage, lock and manifest hashes, source status hashes, registered roster/owner-reference/tape hashes, `jobs` with unique allocation ID, outer digest and measured seconds, and ordered `pairs`. Each pair has master_seed, index, arm_order, initialization_sha256, teacher_sha256, seal_sha256 and an `arms` mapping keyed by `ordinary_kd` and `row_l2_sparse_r1`. Each arm holds complete_sha256, endpoint_sha256, physical_attempts, physical_training_target_presentations, and `article_nll_sums`, exactly 28 finite unrounded native total_nll values aligned to the public reference. The reference's ordered records hold each article ID, owner count, article key SHA256 and panel digest. Changing order or ownership in the original receipts fails the compactor. The compact output SHA must be communicated separately by its producer. Preserve the native originals so the byte chain can be audited. No text, token-level likelihoods, images or model weights enter the compact schema.

## Running the tools

With the merged source checkout available on both systems, set `D=workstreams/tensor_networks/language_small_effect_outcomes` in a shell that supports the following syntax. Use a byte-preserving redirection (PowerShell 7.4+ native output or Python subprocess stdout opened in binary mode). Use each stage flag once. For a pilot-only or infeasible study omit the confirmation flag.

```sh
python -B "$D/compact.py" --lock lock.json --lock-sha256 LOCK_SHA --stage pilot --manifest pilot-manifest.json --manifest-sha256 MANIFEST_SHA > pilot-pack.json
python -B "$D/reduce.py" --lock lock.json --lock-sha256 LOCK_SHA --stage pilot pilot-pack.json PILOT_SHA --stage confirmation confirm-pack.json CONFIRM_SHA > tables.json
python -B "$D/test_synthetic.py" --reviewer-dir workstreams/reviewer/language_small_effect
```

The per-seed order is recorded once in `master_seed_order` for each stage. `primary_28` and `fixed_26` carry both arms' per-seed mean NLL and PPL as well as the arithmetic mean seed NLL and its exponential. Each of the 54 article-omission rows includes the omitted ID, remaining owned count, signed difference for each seed, arithmetic mean and the geometric paired PPL ratio. See `registered_confirmation` for the reviewer's paired 95% interval with its signed original, revised and practical thresholds. A pending or incomplete confirmation has no such inference. Read the signs in units of candidate minus ordinary KD nats per owned token. Article removals reuse the same trained models and do not create independent seeds.

The compact input hashes refer to exact bytes. The owner reference is versioned at 7d1eab40e62fea0f35bef531a918775f1fbcd098 and the inference source at 638f762a9ff0f198a16ade84a182e315458a7399. Supply the two reviewed source files `inference.py` and `decision.py` in the same directory with SciPy available. The reducer verifies their exact SHA256 before import.

The validation used 896 synthetic article sidecars across 8 pilot and 8 confirmation pairs. It exercised an exact positive primary estimate with a negative fixed26 estimate, all 54 sensitivity denominators and 432 signed leave-one-article-out contrasts per stage shape, unequal per-seed PPLs, a collapsed paired interval, native checksum/ownership rejection, missing and swapped pairs, lock provenance, and aggregation of repeated outer Job references. The seven automated tests passed under Python/SciPy on one CPU process. No live stage score was requested or examined for these checks.
