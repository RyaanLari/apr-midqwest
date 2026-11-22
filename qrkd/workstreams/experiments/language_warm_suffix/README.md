# W2-WARM-R1-SUFFIX paired continuation

Both arms independently restore the same ordinary-KD step-127 file, with SHA-256 `d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614`. The designated GPU executes ordinary KD first, then the same native base with sparse R1 at λ=4. Each arm adds 127 logical updates and 32,779 owned training targets to the common 32,976-target prefix. The terminal 254-step score is the sole new evaluation, using the same 28 articles and 118,080 owners per arm. Retain the fixed 26-article sensitivity by removing row3141 and row3266 from the saved sums. [Canonical registration](../../../research/protocols/W2-WARM-R1-SUFFIX-registration.json)

## Native restore and measurement

The driver verifies the historical full checkpoint bytes and the fresh GPU/output custody. For each arm it restores the archived model, AdamW groups/moments/counters, native AMP state and both generators. The independent verifier hashes the actual in-memory model and all original Adam slots before any new forward, plus the actual restored RNG and scaler. It checks them directly against the archived file. Both arms must bind identical restoration fingerprints. The original file is read-only and rehashed before collection. No new anchor calibration, initial-weight fit or score at update 127 runs.

The authoritative execution-plan JSON binds exact warm arms and scientific/physical endpoint caps. `legacy-dose-construction-plan.json` records the preexisting utility source used solely to build matched tape and scorer inputs. Its historical doses, old arm weights and initial endpoint list do not drive training or scoring.

The original native trainer runs the same supervised and KD losses. At suffix global update 164, the first B1 contains one valid predictor at absolute offset 2879 and no eligible edge. The native sparse receipt has one semantic key, zero occurrences and an empty raw auxiliary-loss map. Both arms apply the base objective for that B4 using the same 256 owned targets. Across the treatment there are 504 applied ordered occurrences including repeats. No substitute feature window or pair is introduced.

The single supervised process has up to 300 seconds inclusive, 262 physical precharges total, 131 per arm, 127 applied updates per arm, and at most four verified AMP skips per arm. A real native skip records inf, zero Adam callbacks, no parameter or Adam state advance, and restored CPU/CUDA RNG before any same-cursor retry. The fourth skip consumes its charge and stops that arm before another attempt. Preserve a failed phase and its checkpoint without automatic relaunch. The original checkpoints, candidate checkpoints and scores are retained separately. Fit and evaluation records store native synchronized timings, physical presentations, all article sufficient statistics, and PyTorch allocated/reserved peaks. The equal-token method comparison does not imply equal cost.

Observed prior duration forecasts about 132 seconds for both suffixes with evaluation and original overhead. The independent restoration checks add new archive I/O. Allow about 130–170 seconds as a planning range. The exact initial and final hashes are included inside the 300-second band. Require 1.5 GiB incremental free space for two latest checkpoints and atomic replacement headroom. The earlier peer free-space preflight reported more than 456 GB.

## Dependencies and replay

Keep the original L2 device identity and utility parent outputs, the same approved CPU4 feeder and hardware, and a fresh output on the peer. Use the same seven-file common release directory, separate GPT-2 model and SPEC-002 language source, corrected P1 fit ledger and existing 28-article full validation projection. No new input transfer is required.

| Argument | Immutable source |
|---|---|
| `--checkpoint` | Existing untouched `W2-LU1-R1/ordinary_kd/student.latest.pt` |
| `--protocol` | `03e3d246145dbdf5ef33ee3b87bba7ab2506f6b8:research/protocols/W2-WARM-R1-SUFFIX-registration.json` |
| `--restore-verifier` | `a40eb0fce957dbcb718ad2fc01a6077ad42f840e:workstreams/tensor_networks/language_warm_suffix/restore.py` |
| `--suffix-witness` | `090a4b3b51a7890a606375bcce0f3984be5d40ef:workstreams/tensor_networks/language_warm_suffix/full-suffix.json` |
| `--warm-probe` | `7af63038322769c6aa2980b8f25debd28cc03484:handoff/language-minilm-v1/peer/w2-warm-r1-pre/COMPLETE.json` |
| `--warm-review` | `3ef58186a23146179290b0ec8b62ac34c29c9590:workstreams/tensor_networks/language_warm_r1/independent.json` |
| `--row-l2-terminal` | `5f3d8d31483eb36e3f1487450f6a8ef6c82acb47:handoff/language-minilm-v1/peer/w2-l2-r1-gpu/NATIVE-ANALYSIS.json` |
| `--row-l2-review` | `ffea140:workstreams/reviewer/language_row_l2/TERMINAL_REVIEW.json` |
| `--host-preflight` | `1094cf7447164fc67ead9e19455f30c9df817c56:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/PROBE.json` |

Reuse the exact prior MiniLM and utility helper directories, GMATCH two-file source, EFF benchmark and sibling `fit_hidden.npz`, original recovery AMP observer and existing utility fit witness. The fit witness binds the immutable previous custody helper. The suffix witness is separately frozen and checked against every new batch and live semantic receipt. The gate template is inactive. Device release requires the canonical new review literal `accepted_warm_suffix_source`, its full exact source map, a separately hashed positive gate and the hard supervised wall. End CPU model work before the scheduled GPU phase. The outer supervisor caps the entire invocation including setup, both arms, scoring and preservation.

~~~powershell
& $py -s -B -X utf8 $runner --mode gpu --base-root $nativeRoot --input-root $releasedInputs --utility-root $utilityRunner --minilm-root $miniRunner --gmatch-root $gmatchRunner --efficiency-runner $bench --validation-projection $fullValidation --output $freshOutput --prior-utility-dir $originalUtility --checkpoint $ordinaryArchivedState --protocol $registration --restore-verifier $restoreVerifier --suffix-witness $suffixWitness --warm-probe $warmProbe --warm-review $warmProbeReview --row-l2-terminal $l2Terminal --row-l2-review $l2Review --host-preflight $hostPreflight --gate $authorizedGate --gate-sha256 $gateSha --independent-review $independentSourceReview --stop-file $stop --amp-observer $nativeAmp --fit-witness $priorFitWitness --owner-id $peerNativeOwner --cpu-core 4
~~~

The local CPU check reconstructs the exact 254-batch prescription from the original tokenizer and corrected P1 fit ledger. It tests the native empty relation on actual step-164 tokens with synthetic hidden rows, the precharge cap and ordinary and treatment AMP paths. The separate verified Tensor routine tests rejected altered moments, counters, scaler, RNG, model and parameter order. No local full model, fitted update or evaluation runs in these source tests.

~~~powershell
& $py -s -B -X utf8 $runner --mode describe
& $py -s -B -X utf8 workstreams/experiments/language_warm_suffix/test_suffix.py --native-root $nativeRoot --utility-root $utilityRunner --ledger $p1FitLedger --tokenizer $originalTokenizer --witness $suffixWitness
~~~
