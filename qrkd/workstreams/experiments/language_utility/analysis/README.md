# W2-LU1 receipt audit

This outcome-free analysis was written against the frozen 70493a7 native result schema. It compares candidate λ=4 minus ordinary KD, registered λ=.025 minus KD, and candidate λ=4 minus registered λ=.025. Each calculation uses the same fixed seed 209837 and the 127-update endpoint. No model, tokenizer, scorer or CUDA runtime is loaded during a receipt audit.

Supply the actual approved gate's SHA-256 from the coordinator's published custody record. Use the complete returned W2-LU1-R1 directory, with the native gate, compiled plan, runtime identity, provenance, budget journal, aggregate status, three per-arm receipts and update logs, and all 84 article sidecars. Output is outside the readonly native return directory.

~~~powershell
$analysis = 'workstreams/experiments/language_utility/analysis'
& $py -s -B -X utf8 (Join-Path $analysis 'verify.py') --run-dir $nativeReturn --gate-sha256 $approvedGateSha --output $auditJSON
~~~

Add --require-checkpoints to insist on all three saved archives. If present, archive bytes are SHA-256 checked even without the flag. The verifier does not deserialize checkpoint tensors. Add --bootstrap for the predeclared descriptive 95% percentile interval from 10,000 article-resamples with NumPy PCG64 seed 219837. The primary check and arithmetic require only the standard library.

## Exact identities and scope

- Native plan semantic SHA 54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5 binds the original train and model provenance, one-factor arm recipe, registered order, 32,976 training owners per arm, and validation roster.
- Fit-only witness SHA 837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791 reconstructs 127 logical B4 updates from the released train payload and pinned GPT-2 tokenizer. Its ordered R1 key and tuple digest is a20bcb22d325ee7e5025baa41ef3774eb245ee4c8fc60c6c7bd308797560a650, including token IDs and repeated pairs. The receipt checker validates per-update counts in all arms, applied AMP steps, weight-specific logged loss arithmetic, and the full pair/order digest in both relation arms. The runner records no input token IDs for ordinary KD, so its input identity rests on the signed plan and the matching update-count witness.
- The verifier reconstructs all 118,080 validation positions and per-article owner hashes from the 28 predeclared articles. It rejects omissions and any reordering of the receipt rows or native sidecars.
- It computes each arm's NLL as a token-weighted pooled mean and PPL as its exponent. For each signed comparison it records the pooled delta and PPL ratio, article means and signed contributions, sign counts, median and leave-one-article-out range. The 0.02-nat practical band follows the prospective 16-ULP boundary convention.
- The registered span sensitivity uses the same scores and omits wikitext2:dev:row3141 and wikitext2:dev:row3266. The retained 26 articles contain 115,741 owned targets with owner digest e294def784c79ca283cd7a403d7d8a8ee053adbbdb4acb6668e00872886fd8dc. Primary status stays with all 28. This fixed one-seed development comparison cannot estimate generalization across initializations.

## Verification without outcomes

~~~powershell
& $py -s -B -X utf8 (Join-Path $analysis 'test_verify.py')
& $py -s -B -X utf8 (Join-Path $analysis 'freeze_witness.py') --base-root $nativeBase --ledger $pinnedLedger --tokenizer $pinnedTokenizer --output $newWitness
~~~

The reconstruction uses the pinned native source and public fit inputs on CPU. It reads no training outcomes or protected data. The synthetic cases verify unequal token weighting, exact signs, all three differences, the threshold boundary, omission and order errors, mutated plan tape, changed semantic token IDs, dropped repeated pair, skipped AMP update, and wrong loss weight. A synthetic full-budget receipt also rejects a mix of changed per-step token counts that preserves the global count.
