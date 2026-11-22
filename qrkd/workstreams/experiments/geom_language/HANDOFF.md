# WikiText-2 geometry continuation

The fit-only screen completed at source 18c7583072f633acff84455e0a2aa4139a64de41. The pre-score native-rank clarification and blind gate were executed at 5091a15a7489ea130de4a18e5e121118c8c9178c. The result and sealed-fit guard are recorded at 20ffca4c0d217fd0a49b7686206caaa21b393263.

- Fit-only raw directory artifacts/geom001-w2-fit-v1. PID 1340 exited 0 and retained 96 cells, two exact-vocabulary B4 updates and their fit-only hidden banks.
- Blind readiness raw directory artifacts/geom001-w2-readiness-v1. PID 25260 exited 0 with 11 of 24 terminal C01 records and 0 outcomes opened.
- The active REP/C01 lease is unchanged. The resolver uses only paths until all 24 records are present. It then preserves the actual C01 winning slot irrespective of the geometry fit gate. Selected-resource calibration and causal development share that winner and the same v2 train and development roster.
- A causal process uses the existing actual GPU lease. Its selected-slot timing mode additionally runs six true fit-only native or altered B4 steps. Every paired seed and arm then uses the full 127-update dose and exact development owner IDs in the production mode. These commands remain pending the C01 dependency and scheduled custody.

[Fit report](../reports/GEOM-001_W2.md) · [Exact evidence IDs](../../../research/evidence/GEOM-001-W2-V1.json) · [GPU custody](../rep001/CUSTODY.md)

## Resolver and selected stages

Run the resolver after the registered C01 slots are terminal. It retains the actual C01 study and candidate receipt hashes, and writes selection.json only for a valid native winner with geometry ready.

~~~powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
$c = 'C:/Users/Ryaan/Desktop/qrkd'
$tool = 'workstreams/experiments/geom_language/run.py'
$base = 'artifacts/base002-language-cuda-source-de70cf1'
$study = 'artifacts/rep001-base002-v2-interleave-02/language-c01'
$fit = 'artifacts/geom001-w2-fit-v1'
$selection = 'artifacts/geom001-w2-selection-final'
& $py -s -B -X utf8 $tool --mode resolve --base-root $base --study $study --fit-probe $fit --output $selection --wall-minutes 3
~~~

During an assigned exclusive CUDA slot, retain the original pinned model/runtime and use the selected geometry identity. A complete calibration receipt can calibrate the native C01-based wall planning range. The run stores independent per-arm and per-seed checkpoints using the normal source writer, and scores the released development lane.

~~~powershell
$source = @('--base-root',$base,'--device','cuda','--selection',"$selection/selection.json",
  '--model',"$c/artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model",
  '--language',"$c/artifacts/spec002-language-sources-20261122T045645Z",
  '--ledger-dir',"$c/artifacts/proto001-wikitext-articles-v2")
& $py -s -B -X utf8 $tool --mode calibrate @source --output artifacts/geom001-w2-calibration --wall-minutes 15
& $py -s -B -X utf8 $tool --mode run @source --output artifacts/geom001-w2-causal --wall-minutes 180
~~~

If the administrative boundary interrupts production, append --resume using the same source, selection and output directory after the prior writer exits. Preserve the partial checkpoint bytes and the source slot identity. Use a fresh path for a different scientific recipe.
