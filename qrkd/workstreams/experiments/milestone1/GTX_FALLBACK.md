# Milestone 1 GTX 1650 fallback

On November 22, 2026, the requested desktop stopped at preflight with an RTX 4070 Laptop GPU detected and zero calibration or fit updates. Exclusive fit custody transferred in 136f14fc143549c96b63ed0e7942581c57a29d0f, citing the independently fetched desktop partial 649ffa7bbcd17a4c73b4b39adb714b9ae8122650. The original experiment identifier is wikitext2-4080-four-v1. The actual run is wikitext2-4080-four-v1-gtx1650-fallback-r1 on the GTX 1650 with Max-Q Design.

The launcher at ab334522e5d45afd4f32d80e20bd5417b69edc32 verifies the seven original frozen release members against cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef. It reads the original milestone roster in its recorded order from the desktop manifest. It resolves each of the four methods against the clean native runner de70cf1dd6c0f57ef59455a8eefe5c493c5d722e and verifies the applied training-only calibration from the same device, interpreter, teacher, data, settings and paired schedules. The original runtime is Torch 2.7.1+cu118, float16 frozen public GPT-2 teacher, native CUDA AMP on ordinal 0, AdamW, and one pinned logical CPU 4. The driver is 546.29. This invocation adds zero calibration updates.

| Order | Native family | Slot | Seed | Fixed updates | Fit owned targets | Development owned targets |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | ordinary_kd | 3 | 104729 | 127 | 32,812 | 129,276 |
| 2 | trig_r1 | 0 | 104729 | 127 | 32,812 | 129,276 |
| 3 | ordinary_kd | 3 | 104759 | 127 | 32,805 | 129,276 |
| 4 | trig_r1 | 0 | 104759 | 127 | 32,805 | 129,276 |

The paired queue digest is 93ba2f9903b3554f889c861a4bd9fb5af51512793c52677e21573fe766caf2f0. Per seed, both methods use the same initialization, ordered token windows and development owners. Both use β=.5 and T=2. The native differentiable trig R1 branch uses λ=.025 and scale 1. Native KD contributes no relation. Development scores use the full vocabulary and token-weighted next-token NLL. Every endpoint saves the underlying per-document sums, paired identities, progress trace and optimizer checkpoint. The raw owner lane was train/dev. Final and confirmation groups were outside this run.

## Exact commands and raw records

Run from C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd. The first observed run used these paths.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$tool = 'workstreams/experiments/milestone1/four_w2.py'
$base = 'artifacts/base002-language-cuda-source-de70cf1'
$ledger = 'C:/Users/Ryaan/Desktop/qrkd/artifacts/proto001-wikitext-articles-v2'
$model = 'C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model'
$language = 'C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-language-sources-20261122T045645Z'
$cal = 'artifacts/rep001-base002-v2-interleave-02/language-calibration'
$out = Join-Path (Get-Location) 'artifacts/wikitext2-4080-four-v1-gtx1650-fallback-r1'
$stop = Join-Path $out 'pause.request'
& $py -s -B -X utf8 $tool --check-local-fallback --base-root $base --ledger-dir $ledger --model $model --language $language --calibration-dir $cal
& $py -s -B -X utf8 $tool --local-fallback --base-root $base --ledger-dir $ledger --model $model --language $language --calibration-dir $cal --output $out --wall-minutes 45 --stop-file $stop
~~~

The preflight performs source, corpus, calibration, physical GPU and exclusivity checks without Torch or model execution. Use its JSON output to verify mode identity, seven input members and roster. The designated device guard checks exact name, UUID and driver. The single laptop custody lease and the native output segment lock cover execution. The launcher also verifies the loaded FP16 teacher tensor digest and the exact fit/dev disjointness before constructing native jobs.

The actual PID and argv are in launches.jsonl. trial-process-cost.jsonl records new shared setup. Each terminal native receipt records fit plus development time. Each endpoint seal binds the receipt, setup, progress and archived checkpoint. segment-exits.jsonl records job-process wall, shared new setup, historical calibration and charged panel cold wall. The outer PowerShell invocation records its exit separately in actual-process-exit.json. Historical calibration wall is included once in the accounting cold total. It was measured before the fallback launch and adds no time to the actual invocation duration. Each number includes its stated scope.

~~~powershell
& $py -s -B -X utf8 workstreams/experiments/milestone1/audit_gtx_fallback.py $out --require-terminal
~~~

The audit is read-only. It recomputes fit and development denominators, all logged objective reductions, executed relation identity, NLL and perplexity arithmetic, exact pairing and checkpoint hashes. Actual endpoint and paired outcomes describe this two-seed development panel. The device is a consumer GPU running the classical equivalent of a quantum-derived kernel.
