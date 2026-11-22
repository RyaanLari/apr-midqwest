# W2-MINILM1 replay

W2-MINILM1 adds one causal MiniLMv2-style arm to the locked WikiText-2 utility pilot. It uses the original GPT-2 teacher and native six-layer student, seed 209837, identical initialization and ordered fitting tape, and the same native CE and ordinary KD objective. The additional loss uses actual Q, K and V from the final GPT-2 attention block. QQ, KK and VV row distributions use 12 common relation heads, each role's own square-root head-width scaling, and teacher-to-student KL. The decoder adaptation takes the later endpoint of each native directed occurrence as its query and only admits earlier or self eligible anchors in the first physical row's causal support. It averages three routes, heads and query occurrences, preserving the repeated edge. The paper uses an equal-weight sum of selected routes. Matching the term gradient fixes the local effect of the mean's normalization. [Wang et al., MiniLMv2, equations 5–8](https://aclanthology.org/2021.findings-acl.188/)

Before any fitted update, the run measures full student parameter gradients in the first four nondegenerate logical B4s at the shared initialization. The loss is supported on the native first physical microbatch of one window. The locked model has dropout zero. The R1 and MiniLM gradients share the exact same materialized student and frozen-teacher forward per anchor. A single fixed MiniLM coefficient matches the square-root ratio of pooled squared norms to native R1 with λ=4. This calibration does not update weights or score development. It measures initial relation strength over four fit examples, and the gradient directions and later magnitudes can differ.

The CLI reuses the exact utility trainer, native optimizer, RNG checkpoint mechanism and per-article evaluator. The single added arm must apply all 127 updates with 32,976 owned training targets and score the same 118,080 owned development targets across all 28 W2-LU1 articles. It requires compatible signed prior training/custody metadata for all three existing utility arms and opens no prior development scores as input to design, calibration or optimization. No original fit is rerun. The registered interpretation is one paired development seed. The registered protocol is b68f32b3fe547e1a32739555ca4b81fe6b689660.

## Source and data

- This directory's run_minilm.py and adapter.py must sit together.
- Use objective.py from classical baseline commit e064532b742d1c8538f5eb00b8d909dd7c481670 at workstreams/classical_baselines/language_minilm/objective.py. The exact bytes must have SHA-256 fabb2b25ba4adbb5cd47cecfa1f73def6ab08c2fffc8df8d2d1024abf5019286.
- Use the immutable utility bundle from 70493a7c87577aaefc97c0944658ab17dc8cdd2f, the previously pinned EFF benchmark.py and its adjacent fit_hidden.npz, and native clean de70cf1 code.
- Use the already verified seven original input files and GPT-2 model plus the independently reconstructed public whole validation projection used by W2-LU1. It has SHA-256 754209fae56bde49e91cfd741861530c721589e29d9d515be806863f6de69a9c. No new input transfer or data lane is necessary.

## Commands

Use the same project Python, GPU, eligible single writer, and logical CPU as the prior W2-LU1 remote run. Obtain the new absolute output path fingerprint for W2-MINILM1 from the pinned utility probe. Supply the coordinator-approved exact gate and byte digest. gate-template.json is an inert documentation example. Account the actual prior initial-pilot and campaign GPU wall before activation. The new invocation is bounded by 30 minutes including external drain, 127 actual fitted updates, four calibrated relation-gradient anchors and 118,080 evaluation targets. The cumulative signed budgets retain earlier work. The cooperative reserve is 45 seconds.

~~~powershell
& $py -s -B -X utf8 $pinnedUtilityRun --probe-host --output $miniOutput
& $py -s -B -X utf8 $miniRunner --mode gpu --base-root $nativeBase --input-root $inputRoot --utility-root $pinnedUtilityRoot --efficiency-runner $pinnedEffRunner --validation-projection $pinnedValidation --objective $pinnedMiniObjective --output $miniOutput --prior-utility-dir $closedUtilityOutput --gate $approvedMiniGate --gate-sha256 $approvedMiniGateSha --owner-id $soleRemoteNativeThread --stop-file $cooperativeStop --segment-minutes 30 --cpu-core 4
~~~

The Budget journal binds cumulative wall and operation charges to the exact output. Use the same gate and location to resume a safely drained checkpoint. Interrupted calibration anchors remain charged and their evidence is retained. Update traces include synchronous complete-step wall and allocated/reserved peak bytes with their baselines. The final native receipts include per-article totals and the byte-pinned student/Adam/AMP/RNG checkpoint. Shared preparation, calibration, fit and scoring are included in native invocation wall. Checkpoint and article logs permit separate accounting. The runner has no network or publication operation.

The CPU rehearsal uses actual fit-only Q/K/V taps and both native gradients without training, scoring or touching CUDA. Its illustrative coefficient is device-specific. The remote run calibrates again prospectively on the actual AMP device before fitting.

~~~powershell
& $py -s -B -X utf8 $miniRunner --mode cpu-dry --base-root $nativeBase --input-root $inputRoot --utility-root $pinnedUtilityRoot --efficiency-runner $pinnedEffRunner --validation-projection $pinnedValidation --objective $pinnedMiniObjective --output $newCpuDryOutput --cpu-core 1
~~~
