# EFF-LM-01 remote language efficiency benchmark

The benchmark compares the same mathematical fidelity within each dense and candidate pair. R1 compares native dense with native trig. R2 compares native dense with the existing exact four-parity transfer product at de70cf1. The measurement uses a physical RTX 4080 when available and permits an observed RTX 4070 Laptop GPU. The sole nominated remote operator runs GPU work. This source package does not change Milestone 1 or its hardware guard.

## Replay

Keep benchmark.py and fit_hidden.npz together. Use Python 3.11 and the project environment described by configs/environment/windows-cu118-language.lock.txt. The validated local Torch build is 2.7.1+cu118 with Transformers 4.51.3, Tokenizers 0.21.4 and NumPy 1.26.4. The parent checkout at de70cf1dd6c0f57ef59455a8eefe5c493c5d722e must be clean. Its source is read directly. A separate results/artifacts directory can sit outside it.

--input-root is the root where the cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef seven-file archive was extracted. That root contains the following entries.

~~~text
spec002-gpt2-checkpoint-20261122T050508Z/acquisition.json
spec002-gpt2-checkpoint-20261122T050508Z/model/   [pinned model/tokenizer files]
spec002-language-sources-20261122T045645Z/manifest.json
spec002-language-sources-20261122T045645Z/prepared/wikitext2-train.jsonl
proto001-wikitext-articles-v2/language-manifest.json
proto001-wikitext-articles-v2/wikitext2.selected.json
proto001-wikitext-articles-v2/wikitext2.train.jsonl
proto001-wikitext-articles-v2/wikitext2.dev.jsonl
~~~

The native source checks all model and tokenizer files against acquisition.json, including model.safetensors. The development file is read as bytes for its release checksum. Modeling uses only the approved training lane. The runner has no development scorer and makes no network requests.

~~~powershell
$py = '<project Python executable>'
$tool = '<absolute path to benchmark.py>'
$base = '<clean de70cf1 checkout>'
$inputs = '<verified extraction and model root>'
$out = '<new remote EFF-LM-01-R1 output directory>'
$stop = '<external stop marker path>'
& $py -s -B -X utf8 $tool --mode gpu --execution-id EFF-LM-01-R1 --base-root $base --input-root $inputs --output $out --device-policy auto-eligible --wall-minutes 27 --stop-file $stop
~~~

Device choices are auto-eligible, rtx4080 and rtx4070-laptop. The auto policy selects the 4080 first when detected, then the eligible 4070 Laptop. The runner verifies actual CUDA ordinal zero against the selected physical device, including PyTorch UUID where provided. It keeps an existing CUDA visibility restriction. Record any externally set visibility with the replay. Supply --cpu-core 4 if logical CPU 4 is available to the process, or use another fixed available core. Without a CPU option the process inherits host affinity and uses one intra-op and inter-op thread. The cooperative wall limit is 27 minutes by default and applies between operations. The remote allocation is at most 30 minutes including drain. Keep partials if interrupted.

CPU dry keeps both comparison panels, native loss routing, teacher detachment and full raw input VJPs. It performs zero optimizer updates and has no GPU timing.

~~~powershell
& $py -s -B -X utf8 $tool --mode cpu-dry --execution-id EFF-LM-01-CPU-DRY-R2 --base-root $base --input-root $inputs --output <new-cpu-output> --cpu-core 1
~~~

## Frozen benchmark

| Scope | Comparisons | Timing |
| --- | --- | --- |
| Four published rows and four directed occurrences, including one duplicate | Dense versus native trig R1 and dense versus exact four-parity R2 | FP32 forward plus signed raw student-input VJP. Four warmup calls per mode, then six alternating-order blocks with 16 calls per block |
| Sixteen rematerialized anchor rows and ordered occurrences from all B4 windows | Same R1 and R2 comparisons. Each window supplies its own four edges and shares no edges with other windows | Same warm timing scheme |
| Native B4×128 optimizer step on seed 104729 and its first registered tape entry | Ordinary KD slot 3, dense R1 and native trig R1 slot 0, dense R2 and analytic R2 at the same .025 coefficient | One warmup per backend, then two timed rounds in forward and reverse order. Each attempt restores the student and dropout seed and creates fresh AdamW and GradScaler state. Fifteen attempts total |

The original published four-row raw fp32 fixture is SHA-256 508460d14fa53788bad3daeed035e7a1ba38b9def0a1a94f3471544c2b60f4e7 from 499ef38726e1a5dcdc48ec95dc27eda24e99893b. The second kernel panel uses this host's real student and teacher native final layer-norm taps. The native complete step uses the formal relation on the first logical row and the supervised and KD losses over all 319 uniquely owned next-token targets. Both R2 variants use a diagnostic common R1-slot hyperparameter recipe with the two-block kernel. This is a same-kernel efficiency comparison. There are no full fits or train trajectories.

Numerical gates compare student and teacher scores and the complete signed student hidden-input VJP. They also verify weighted mean Huber and its raw student derivative with the teacher detached. Gates apply to both panels at float64 tolerance 1e−11 and float32 tolerances 3e−6 for pair values and 3e−7 for input gradients. The actual first native step per mode is a warmup and checks routing, parameter gradients and update, native pairs and denominator. Each R1 and R2 step pair must agree within 2e−5 in objective and on the maximum absolute difference of the entire last MLP output projection's weight update. GPU encoding uses native FP16 AMP and FP16 teacher, FP32 student parameters and relation, GradScaler, standard full vocabulary tiled CE/KD, and deterministic Torch operations. TF32 is disabled. R1 and R2 candidates use existing eager Torch implementations.

## Measurements and files

result.json includes compact summaries, all timings and raw paired block records. Per operation it reports synchronized monotonic wall time and CUDA event duration. Event duration is elapsed CUDA stream time and includes idle gaps between launches. Peaks in bytes are separate allocated and reserved counters, each with its baseline, absolute peak and delta after a reset. The allocator is warm. Only interpret paired peak differences alongside their recorded baselines. Each complete step includes teacher and student forward, exact masked output losses, relation if enabled, backward and optimizer/scaler operations. It excludes model loading, restoring the identical initial state, setting RNG, constructing the optimizer/scaler, event construction, source verification and post-step witnesses. Whole invocation wall and individual import/setup phases are reported separately.

events.jsonl records stage boundaries and disposable step starts and ends. environment.json records actual device, driver, memory, precision, runtime and fingerprint. A failure preserves completed observations, traceback, resource counts and an exit code. Report endpoint timing as this benchmark only. Macro pairs have two timed repeats per mode and the raw measurements should accompany any summary. This run consumes zero physical quantum shots.
