# GTX 1650 enrollment and terminal review

The exclusive fallback begins from launcher `ab334522e5d45afd4f32d80e20bd5417b69edc32` and 37 verified native source files at `de70cf1dd6c0f57ef59455a8eefe5c493c5d722e`. The collector checked the full queue in its fixed order, both training tapes, the fixed frozen teacher, and 129,276 development targets. Initial PID 20568 and GPU UUID are recorded. The reused calibration and all four pending evaluations belong to the same GTX 1650. [Observed enrollment](fallback_enrollment.json)

Realized edge counts are 508 for seed 104729 and 506 for 104759. At step 110 of 104759 only two token positions in the first window are eligible, so edge (0,1) occurs twice. Every relation key, original token ID, absolute offset and ordered edge occurrence has a prespecified comparison hash. The historical dense progress journals match both hashes and all 254 reconstructed CE/KD/Huber objectives. In-memory mutations include swapped devices, slots, coefficient, temperature, ownership, tape, initialization, wrong scores and dense-versus-trig mislabelling. [Independent edge tapes](relation_schedule.json) · [Inspector checks](inspector_tests.json)

For each terminal cell the inspector rehashes the retained student checkpoint, checks all 127 per-update doses against raw owners, and computes mean NLL from summed document NLL divided by total owned tokens. It also calculates the unweighted article mean as a diagnostic. The effect is trig R1 minus ordinary KD. A negative NLL difference favors trig. `active_wall_s` covers the individual job. `invocation_all_in_wall_s` covers the complete actual process interval. If several segments are needed the inspector reports their sum. The registered cold workload separately adds shared preparation once and charges the previously measured calibration. The earlier RTX 4080 return has zero measured fits.

```powershell
$gpuRun = 'C:/Users/Ryaan/.codex/worktrees/qrkd-experiments/qrkd/artifacts/wikitext2-4080-four-v1-gtx1650-fallback-r1'
$native = 'de70cf1dd6c0f57ef59455a8eefe5c493c5d722e'
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/milestone1/inspect_fallback.py $gpuRun --source $native --enrollment-only
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/milestone1/inspect_fallback.py $gpuRun --source $native
```
