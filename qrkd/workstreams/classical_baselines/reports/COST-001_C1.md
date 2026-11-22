# COST-001 C1 · Whole-step cost reconciliation

## Sources and scope

The run instruments one genuine TRAIN-001 MNIST student step and reconciles
completed CPU and CUDA receipts, ideal gradient checks and conditional device
schedules. It uses the accepted train-only first batch and pair draws. The
teacher is the saved compact CNN from 24 supervised updates. The student
initialization, weights, native feature taps and normal combined losses match
TRAIN-001. The bases for the comparison are written S02 R2 fidelity, the
accepted REF-001 dense reference, the TN-003 same-kernel exact MPS backend and
the EXT-001 D1 schedules. This packet provides bounded F01 evidence.
[Train integration and original resources](../../experiments/reports/TRAIN-001_T1.md) ·
[EXP-001 instrument replay](../../experiments/reports/EXP-001_X1.md) ·
[Frozen protocol](../../../research/protocols/COST-001-v1.md)

Frozen protocol commit `9e2a374c6305b05124a150adcb1683860b6bc6b5`. The first runner
completed at `d3497c1459c5c35fba71d48c42dbfad962c81cac`. The follow-up at `bdf8e344985f74023c4e69322b9a932cf736625c`
also checked actual MPS bond shapes and bytes, and tested changes to the
cache inputs. Both runs passed under the frozen thresholds. Four accounting
unit tests passed. No fresh accelerator or QPU calls were issued. All data
were local MNIST official training files verified against the declared release.
[Both run hashes and source identities](../../../research/evidence/COST-001-C1.json)

## Measured classical path

The 16-image order and draw contain four semantic groups, eight ordered
quantum relation occurrences, six nonself occurrences, five distinct
unordered nonself pairs and two diagonals. There are 16 ordered endpoint
occurrences and four distinct encoded endpoint rows per bank. The native
step also used 16 distance pairs and 24 angle triplets. Every genuinely
executed uncached step had one student and one frozen teacher forward, one
student backward and one optimizer update. Grouped bank calls were two per
side. The exact dense relation called the kernel once per side and encoded four
192-coordinate rows. Each side executed 752 logical grouping additions, 32
grouped Ry gates and 24 logical CNOT instances in the full-state dense
reference. It materialized a logical 256-byte final-state batch. The exact
MPS path removed the shared final staircase for fidelity, allocated bonds
[2,2,2], and reported 384 logical site bytes per side. The instrument
recomputed those shape-derived quantities from actual state/endpoint metadata.

The host input contained 12,544 raw image bytes. The step materialized 50,176
FP32 image bytes and 128 int64 label bytes, and the student had 6,900 bytes
each of parameter and gradient payloads. Each timed CPU run called the
trainer's synchronization boundary before and after the step. CPU only
execution involved zero GPU transfer or synchronization calls. No payload
estimate is treated as peak allocator memory.

| CPU mode | Step wall observations (ms) | Teacher forwards | Teacher kernels | Cache builds | Retained logical cache bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense uncached | 96.71 | 1 | 1 | 0 | 0 |
| dense cold | 38.43 | 1 | 1 | 4 | 28,320 |
| dense warm | 115.93, 28.10, 28.72 | 0 | 0 | 0 | 28,320 |
| mps uncached | 41.75 | 1 | 1 | 0 | 0 |

The CPU objective and individual loss terms exactly replayed the archived
step-one values. The cache preserved the same detached teacher outputs,
sample and grouped banks and ordered relation targets. Its four entries
totaled 28,320 bytes. A changed image pixel, reordered IDs, or a different
teacher identity changed the key. Binding the changed-image key evicted all
four entries. Warm cache and no-cache updates were bitwise equal; exact
dense and MPS parameter updates differed by at most
`2.608e-8`. The tabulated wall intervals include
instrumentation. Order and startup effects, small sample counts and a
0.116 s warm observation preclude a robust speed ranking. The first run's
full stage breakdown and all additional warm observations are retained.

## Verified historical CUDA and replay receipts

| Archived route | Student steps | Per-step wall (ms) | Train interval with checkpoints (s) | Whole process wall (s) |
| --- | ---: | --- | ---: | ---: |
| cpu primary | 8 | 117.98, 111.85, 64.84, 62.31, 79.35, 97.46, 113.33, 66.06 | 0.891 | 4.801 |
| CUDA | 2 | 1131.13, 143.66 | 1.354 | 4.430 |
| cpu replay | 4 | 1052.24, 68.18, 62.71, 82.13 | 1.359 | 2.594 |

The CUDA numbers are from the original GTX 1650 Max-Q probe. Its synchronized
step boundary includes the two explicit `torch.cuda.synchronize` calls as
recorded by source, with the first call immediately preceding the timed
interval. Peak allocated and reserved Torch CUDA memory were 70,358,528
and 73,400,320 bytes after initialization. The original two-step train
interval minus the two measured step intervals was 0.0796 s, which includes
outside-step work as well as checkpoint/logging overhead. TRAIN-001 reported
the GPU adaptive-pooling determinism caveat. The CPU continuation matched
archived primary receipts step for step on IDs, tuple draws, terms and counts.
EXP-001 supplies an earlier independently replayed CPU instrumentation
receipt. Archive hashes verified without launching GPU activity.

The GPU transfer ledger identifies the batch tensor conversion and label
copy, two pair-index `.tolist()` materializations and seven logged scalar
reads from objective, individual terms and correctness. Native dense
validation and gradient tests also use host predicates. Per-link bytes,
implicit synchronization and underlying kernel dispatch are unmeasured.
The classical path uses no physical circuits. The logical gate operations
listed for the simulator do not imply shots or QPU time.

## Conditional device work and occurrence shifts

For overlap, cancel the common final staircase, bind the local gate slots
of one branch followed by the inverse of the other, and count one prepared
register per all-zero return shot. Reusing unordered nonself pairs preserves
all loss occurrences by scattering scores and summing cotangents. The
known full-fidelity diagonal is one. The shared per-branch grouped angle
count is four for the TRAIN Ry model and there are eight rotation
occurrences across two repetitions. A direct gradient setting is a signed
shift of one gate occurrence on one branch. This gives `1 + 4G` settings
per executed nonself pair for a student forward and VJP. D1 projected
mode counts balanced X/Y/Z circuit templates, one residual and one
independent endpoint block and two shifted blocks per occurrence and basis,
reused across endpoint pairs. The predeclared teacher contributes only
unshifted work. [Single-gate parameter shift, S15](https://arxiv.org/abs/1811.11184v1) ·
[D1 scope](../../../research/protocols/EXT-001-D1.md) ·
[D1 accounting amendment](../../../research/protocols/EXT-001-D1-A1.md)

| Schedule at 64 shots/setting | Student settings/step | Teacher settings/materialization | One cold step shots | Ten steps with one teacher build, total shots | Ten steps, average shots/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN-S02-symmetric | 165 | 5 | 10,880 | 105,920 | 10,592 |
| TRAIN-S02-occurrence | 198 | 6 | 13,056 | 127,104 | 12,710.4 |
| D1-YZ2-fidelity | 17,940 | 276 | 1,165,824 | 11,499,264 | 1,149,926.4 |
| D1-YZ2-projected | 2,448 | 72 | 161,280 | 1,571,328 | 157,132.8 |

The independent setting enumeration and D1 receipts agreed at all four
shot points. The ideal two-wire Huber VJP with repeated endpoint
occurrences made 64 single-occurrence
shift-setting calls plus 4 unshifted
student and 4 teacher calls. Its maximum
feature-gradient discrepancy from the accepted live dense Huber VJP was
`2.776e-17`.
Applying one simultaneous plus/minus shift to both tied rotations gave
numerical zero where the derivative is `-sqrt(3)/2`, detecting an invalid
two-call rule.

For the TRAIN symmetric cold 64-shot example there are 10,880 zero-register
initializations, 174,080 logical grouped rotations and 65,280 logical
CNOT instances across shots. Its modeled bound-angle slot payload is
21,760 bytes and its modeled bitstring payload is 10,880 bytes. These
exclude framing and take the declared unfused gate slots as the interface.
Compiler fusion, device topology/connectivity, pulse scheduling, queue,
mitigation, calibration, readout, physical communication and energy
are unmeasured. The raw ledger includes hypothetical serial shot-service
sensitivities at 25, 250, and 2,500 microseconds per shot. Those are an
input choice for a sensitivity calculation. None of the shot counts
establish sufficient measurement accuracy.

## End-to-end accounting and replay

The next table uses observed same-batch CPU stage times and a repeated-stage
model. Its startup term includes 0.166
s of verified data loading and teacher checkpoint setup and a per-student
initialization allowance. Existing teacher supervised updates were already
paid by the archived run. Timing assumes the frozen workload shape at each
step. The CPU model's whole-run column excludes unmeasured additional
evaluation and checkpoint writes. The physical shots column is a separate
TRAIN-S02 conditional scenario, with the same valid target-build count.

| Scenario | Student optimizer steps | Teacher materializations | Modeled CPU ms/step | Modeled CPU total with declared startup (s) | Conditional total shots, q=64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| One cold step | 1 | 1 | 38.43 | 0.207 | 10,880 |
| Ten target builds | 10 | 10 | 38.43 | 0.552 | 108,800 |
| Ten steps, one build | 10 | 1 | 29.69 | 0.465 | 105,920 |
| Three students, one build each | 30 | 3 | 29.69 | 1.064 | 317,760 |
| Three students, one shared build | 30 | 1 | 29.04 | 1.045 | 317,120 |

The final measurement process used one numerical thread on logical CPU 3.
Elapsed work was 0.769 s wall and 0.625 s process CPU.
Peak process resident working set was 512,917,504 bytes and includes
the whole CPU fixture and imported libraries. Reported CPU/GPU methods and
device shot counts are separate resources. This packet estimates no target-
quality frontier or measured physical advantage.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
& $py -s -B -X utf8 -m unittest discover -s tests -p 'test_resource_cost*.py'
& $py -s -B -X utf8 scripts/measure_qrkd_cost.py --retained-artifacts 'C:\Users\Ryaan\Desktop\qrkd\artifacts' --vision-root 'C:\Users\Ryaan\Desktop\qrkd\data\vision' --cpu-index 3 --output 'artifacts/cost001-train-ledger-replay'
```

The two raw stores `artifacts/cost001-train-ledger-20261122T055717Z` and `artifacts/cost001-train-ledger-20261122T060110Z`
are closed to writes. Final ledger SHA-256 is
`7fdcd7764564025dd8efa9f51a4bbafa20c4c9c9e7036b9d821af259ec0bbf47`. Independent review is pending.
No jobs remain active.
