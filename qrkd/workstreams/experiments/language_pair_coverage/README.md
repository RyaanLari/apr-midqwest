# W2-COVER-R1 replay and custody

This arm changes one item in the native λ=4 R1 utility run. It applies the same exact four-wire one-block fidelity and mean Huber to every eligible within-window occurrence over all four physical B1s in a logical B4. Each window contributes its per-occurrence mean times its valid occurrence count divided by the total count over the B4. R1 λ remains 4. The ordered list keeps both (0,1) occurrences and never connects two windows. A zero-pair window contributes zero. The denominator and support are fixed by the tape.

The implementation calls the original native update for CE, KD, optimizer, FP16 AMP and RNG. Its interception changes only the scalar objective on each existing student and detached-teacher forward. It does not rerun the forwards. At λ=0 the function directly delegates to the original routine. The native R1 hidden adapter, scale 1, Huber delta 1, T=2, β=.5, underlying pair graph and exact teacher data are retained.

The registered real tape has 508 physical windows and 2,030 ordered occurrences, compared with 127 windows and 507 occurrences for sparse R1. Ordered relation identity on all windows has SHA-256 e5f115bfaaaef3ff2c19e6e3b2677aeb27b4b9a9fa358859c10bec7987b3a36b. The runner checks this before accepting the final return. All arms use the same seed 209837, initialization, 127 logical updates, 32,976 fitting targets and 118,080 development targets across 28 previously evaluated released validation articles. This is a one-seed development mechanism test. The 26-article sensitivity remains fixed.

If coverage improves over KD by at least .02 nats/token with every leave-one-article-out contrast negative, the registered next step is a separately authorized MiniLM control with the new support and its effective-strength calibration. Broader circuit-specific or fresh-seed claims depend on that matched control. The current scope covers only one extra R1 fit and no protected data.

## Source and commands

Keep run_cover.py, pair_support.py and check_fit.py together. Use the existing clean native de70cf1 checkout, EFF baseline helper and adjacent published fixture, pinned W2-LU1 sources at 70493a7, MiniLM sources at e6d98d3 and receipt-check functions from the frozen R2 utility sources at 6a23fb8. The receipt checks do not run an R2 stage. The positive gate must bind an exact independent numeric signature and the final scored-blind CPU receipt. The frozen protocol is 0ca0d7d:research/protocols/W2-COVER-R1-registration.json with SHA-256 35535867bd7d32affb7e24a5b3ac583ebb8cd12eac18f5908b87f45209b3c563.

~~~powershell
& $py -s -B -X utf8 $coverageRunner --mode cpu-dry --base-root $nativeBase --input-root $pinnedInputs --utility-root $utilitySources --minilm-root $miniSources --receipt-helpers $sourcePinnedReceiptHelpers --efficiency-runner $efficiencySource --output $newCpuDry --cpu-core 1
~~~

The CPU entry point opens only fit/model assets. It uses actual native parameter graphs and a read-only gradient callback. It neither initializes CUDA nor makes an optimizer update, reads development input, or scores development.

The GPU entry point uses the same remote RTX 4070, runtime and sole owner as the completed sparse utility and MiniLM. The original utility controls stay frozen. A trace-validated recovered MiniLM must have its matched complete scientific tape, honest AMP continuation, signed CPU-safe receipts and exact process charges before coverage starts. The new output is a separate directory ending in W2-COVER-R1. Use the utility host probe on that new path and the actual coordinator-authorized gate. The template is inert. The hard outer limit is 900 seconds and the shared GPU lease forbids overlap. The runner charges earlier control/recovery costs in the cumulative grant.

~~~powershell
& $py -s -B -X utf8 $coverageRunner --mode gpu --base-root $nativeBase --input-root $pinnedInputs --utility-root $utilitySources --minilm-root $miniSources --receipt-helpers $sourcePinnedReceiptHelpers --efficiency-runner $efficiencySource --validation-projection $pinnedValidation --prior-utility-dir $closedUtility --prior-minilm-dir $closedSignedMini --output $newCoverage --gate $approvedCoverageGate --gate-sha256 $approvedGateSha --protocol $registeredProtocol --independent-review $actualReviewAsset --cpu-receipt $verifiedCpuDryReceipt --owner-id $sameSoleNativePeer --stop-file $stopMarker --segment-minutes 15 --cpu-core 4
~~~

The final result includes all per-row identities and weights in the raw update log, compared with the registered per-window digest. Timing includes the complete synchronized update and a matched-step comparison to the earlier λ=4 sparse control. Since they run in separate host windows, elapsed differences include host state. New peak allocated and reserved GPU memory are each reported against their operative baselines. Whole process time, native AdamW/AMP/RNG checkpoint and per-article NLL sufficient statistics are retained.
