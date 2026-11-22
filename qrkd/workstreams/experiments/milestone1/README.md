# Exact four native WikiText-2 milestone fits

The laptop inventory finds no completed occurrence of either requested W2 family/slot in the halted study. The earlier dense fidelity R1 slots supply only same-device timing. The corresponding CPU MNIST records are authentic image experiments with 128 B16 updates, 2,048 fit examples consumed per arm and 2,048 development examples. They do not fill the W2 slots. [Exact four-ID inventory](../../../artifacts/milestone1-four-w2-dry-run/four-id-inventory.json)

| Native W2 family and slot | Seed | Owned training targets | Owned development targets | Laptop W2 |
| --- | ---: | ---: | ---: | --- |
| Ordinary KD slot 3 | 104729 | 32,812 | 129,276 | Absent from the halted study |
| Ordinary KD slot 3 | 104759 | 32,805 | 129,276 | Absent from the halted study |
| Trig R1 slot 0 | 104729 | 32,812 | 129,276 | Absent from the halted study |
| Trig R1 slot 0 | 104759 | 32,805 | 129,276 | Absent from the halted study |

Both arms use T=2, β=.5 and scale 1. Trig R1 has λ=.025. Each exact registered sequence has 127 logical updates with unchanged source, teacher, masks and tape. Six completed laptop GTX ordinary-KD reference fits had median wall 447.53 s, range 357.56–585.42 s. Five completed laptop dense-R1 reference fits had median 455.65 s, range 431.22–518.65 s. These times include development and describe the original GTX runs. No desktop timing was collected. [Native queue dry run](../../../artifacts/milestone1-four-w2-dry-run/plan.json) · [Full laptop stop evidence](LAPTOP_CUSTODY.md)

## Modes and replay

four_w2.py lives in the milestone worker scope. Use a clean native BASE source checkout at de70cf1dd6c0f57ef59455a8eefe5c493c5d722e as its read-only dependency. The original comparative source and manifests remain separate. Dry run verifies the source blobs and resolves the four registered trial objects with no Torch import, CUDA initialization, model load or optimizer call.

~~~powershell
$base = 'absolute path to the clean de70cf1 checkout'
$py = 'absolute path to the project interpreter'
$tool = 'absolute path to workstreams/experiments/milestone1/four_w2.py'
$ledger = 'absolute path to the approved whole-article v2 directory'
& $py -s -B -X utf8 $tool --dry-run --base-root $base --ledger-dir $ledger
~~~

Desktop replay requires the actual desktop RTX 4080 and a completed native training-only calibration on its exact runtime and release. It verifies model/tokenizer, train and development payloads, source, architecture, exact tape, calibration and checkpoint identity. It dispatches only those four native LanguageJobs in registered order, uses the normal output writer lock, native AMP and fixed-dose optimizer and bounded administrative stop. Exact run costs include shared preparation, each invocation and safe checkpoint drain. The output path is reusable for an identical interrupted run. The existing laptop output remains suspended.

~~~powershell
$model = 'absolute path to pinned public GPT-2 model directory'
$language = 'absolute path to retained SPEC-002 language provenance'
$calibration = 'absolute path to native RTX training-only calibration'
$output = 'absolute path to the dedicated four-job desktop study'
$stop = 'absolute path to the cooperative desktop stop marker'
& $py -s -B -X utf8 $tool --replay --base-root $base --ledger-dir $ledger --model $model --language $language --calibration-dir $calibration --output $output --wall-minutes 90 --stop-file $stop
~~~

The executed local check was dry-run only. It resolved all four IDs without initializing CUDA or producing fit outcomes.
