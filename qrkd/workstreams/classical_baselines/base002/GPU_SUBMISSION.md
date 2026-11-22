# BASE-002 WikiText-2 GPU submission

**Runner source** [de70cf1](../../../scripts/run_comparative_language.py), full commit de70cf1dd6c0f57ef59455a8eefe5c493c5d722e. The experiments role runs the runner from those tracked repository bytes and uses the named GTX 1650 on CUDA device 0. The original P1 study, seeds, loss coefficients, candidate order and fixed dose are in the [registration](../../../configs/experiments/base002_registration.json). The [language execution](../../../configs/experiments/base002_language_execution.json) fixes precision, checkpoint cadence and independent causal inference batching.

Use the final whole-article WikiText-2 release at canonical artifacts/proto001-wikitext-articles-v2. The [exact submission](../../../configs/experiments/base002_gpu_submission.json) pins SHA-256 7a992eb0fef5b44d01c1af0f60c3ae06c560301fd243a489d37503f19a87bae9 and both corrected schedules. The GPU runner requires the exact SHA-256 of that release's language-manifest.json and then validates the selected ID and train/development bytes against it. The older v1 CPU calibration remains an observed train-only measurement with v1 IDs. It has no role in GPU model fitting or selection.

## Verified prerequisites

- Canonical isolated project interpreter C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe, invoked with -s -B -X utf8. Use the runner checkout as the working directory. No mutable source from other role branches enters the running process.
- Offline model at canonical artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model, OpenAI community GPT-2 at revision 607a30d783dfa663caf39e06633721c8d4cfcd7e. The runner verifies every retained model/tokenizer file against the SPEC-002 acquisition. It loads the public teacher frozen and the six-layer width-384 student from fresh paired initialization. The pinned model config uses a trailing-tile full vocabulary throughout. The tokenizer adds no special tokens.
- CUDA autocast float16, the frozen teacher float16, student parameters float32, exact whole-vocabulary CE and T² KL with the owned-target mask, one microbatch row at a time, and vocabulary head tiles of 8 scored positions in training. Development uses four right-padded independent causal rows per forward, float32 model logits, inference-only head tiles of 128 scored positions, and float64 NLL accumulation.
- The assigned CPU feeder affinity is logical 4 with one Torch and BLAS thread. CPU4 and the ongoing MNIST CPU3 lane are on distinct physical cores, whose sibling sets are {4,5} and {2,3}. The supervisor reserves the one GPU for the invocation duration.

## Invocation

Set runnerRoot to the immutable runner checkout, ledger to the approved whole-article release's language directory, and ledgerHash to the coordinator-supplied SHA-256. Set cal and study to unique ignored artifact directories that the experiments role can write. The sample keeps fixed-trial and equal-compute results under different directories.

~~~powershell
$project = 'C:\Users\Ryaan\Desktop\qrkd'
Set-Location -LiteralPath $runnerRoot
$interpreter = Join-Path $project '.venv\Scripts\python.exe'
$baseArgs = @(
    '--device', 'cuda',
    '--model', (Join-Path $project 'artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model'),
    '--language', (Join-Path $project 'artifacts\spec002-language-sources-20261122T045645Z'),
    '--ledger-dir', $ledger,
    '--ledger-manifest-sha256', $ledgerHash
)
& $interpreter -s -B -X utf8 scripts/run_comparative_language.py @baseArgs --mode calibrate --output $cal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $interpreter -s -B -X utf8 scripts/run_comparative_language.py @baseArgs --mode trial --calibration-dir $cal --output $study --max-new-jobs 24 --wall-minutes $remainingStage1Minutes --stop-file $stopFile
~~~

The GPU calibration performs one actual four-window update at context 128, in dense R1 slot 0 for seed 104729. The raw receipt records owned tokens, update and setup times, optimizer application, dense/trig checks and CUDA peak allocator use. A different data identity, device, loss definition or paired tape prevents later jobs from using its receipt.

| Stage | Additional ordered jobs | Recorded outputs |
|---|---:|---|
| C01 fixed dose | 24 | Full KD and dense R1 six slots × two seeds each |
| Complete C02 fixed dose | 18 | Linear, trig R1 and first-wire HS first three slots × two seeds, alongside the R1 trials already in C01 |
| Descriptive fixed dose | 118 | Remaining twelve-family six-slot entries and task-only/RKD anchors |
| Separate equal compute | 48 | New runs, 3,600 seconds per method group, P1 slot order and one-update checkpoints |

Stage 1 gets the approved 90-minute GPU allocation including calibration. Count only completed paired candidates in development selection once the registered search has reached a declared terminal outcome. Resume partial work before starting another slot of the same grid. A cooperative stop marker or wall deadline yields a durable checkpoint after a completed update or at an independent development batch boundary. The process leaves an administrative pause ledger outside terminal receipts. On resume, use exactly the same source, data SHA, device, calibration, output and arguments, with the stop marker cleared and the new remaining administrative wall allowance. Maximum new jobs is per invocation and counts terminal receipts written in that invocation. To resume a partially completed Stage 1, set the limit to 24 minus the terminal C01 receipts already present. Fixed scientific cost ceilings continue to charge all completed work and the recorded prior attempt time, independently of administrative limits. The OS lock excludes simultaneous writers of one artifact directory. The experiments supervisor retains stdout/stderr, exit status, the outer hardware run interval and phase eligibility.

Keep calibration and study manifests, the exact paired schedules, the job-level progress stream and final checkpoint SHA. Retain terminal per-document NLL sums and the exactly-once target-key digest. Shared setup and the same setup charged cold once per compute group are explicit in the phase summaries. On CUDA, the raw optimizer-attempt record also counts applied updates and AMP skips.

The v1 CPU calibration measured one applied update, 319 owned tokens in 36.5634 seconds wall and 19.0 process CPU seconds. At the observed rate its 127-step slot projects to 4,643.55 update-only seconds. The v1 workload has 129,276 development targets across 2,006 windows, which explains why training-only estimates cannot set a finite full-stage runtime. The corrected v2 prerelease preflight verified 973,782 eligible fit targets and the same 129,276 development targets. Both paired schedules have 127 updates, with 32,812 and 32,805 owned fit targets for the two seeds. Update the rate from actual GPU calibration. The projected fit checkpoint uses roughly 0.37 GB per job based on FP32 student weights and two Adam moment tensors. Stage 1 needs roughly 9 GB of retained checkpoint storage alongside existing artifacts. Measure actual bytes and time after the first completed job.
