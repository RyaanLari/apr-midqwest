# EXT-004 learning-proxy protocol and engineering receipt

November 22, 2026 UTC. The prospective packet supplies a way to test whether a failed feature-bank screen predicts a practically unimportant learning difference. It enumerates every registered four-wire identity on the common vision tap. Material superiority requires beating the structural parent and all named classical, KD and adapted portfolio comparators on the same eight training seeds and held-back images. The original nomination remains empty. The resulting protocol awaits independent review, BASE-002 acceptance and an explicit downstream allocation. No learning was run and neither EXT-004 nor CONF-002 changed status. [Protocol](../../../research/protocols/EXT-004-PREP-D1.md) · [Registered comparisons](../../../configs/experiments/ext004_preparation.json)

| Engineering check | Result |
|---|---:|
| Discovery configurations × paired seeds | 21 × 8 = 168 jobs |
| Directed accuracy comparisons with familywise correction | 46 |
| Conditionally selected contrasts | At most 1 |
| Maximal independent new-domain queue | 11 arms × 8 fresh seeds = 88 jobs |
| Fresh local fit / development groups | 3,072 / 2,048 |
| Separate USPS development reserve | 2,048 groups |
| Distinct student parameters in every arm | 1,725 |
| Synthetic relation objectives with a live raw student VJP | 20 of 20 |
| Maximum absolute centered directional error | 1.26 × 10⁻¹² |
| Real learning updates / real model calls / reserve scores | 0 / 0 / 0 |

The engineering fixtures rejected wrong-source, wrong-bandwidth, wrong-map, reversed-endpoint and incomplete-seed cases. They verified aligned permutation replay, shared schedule hashes, deterministic ties, no-choice behavior and both ±1 percentage-point threshold boundaries. The smallest synthetic raw gradient norm was 3.17 × 10⁻⁶ under this fixture's input distribution. A detached direct teacher target had no autograd dependency on its source. Finite live input derivatives provide an implementation check. Learning quality remains unknown. The complete frozen queue digest is `de2c9bd90b27b0b3e0e59b1017001de4f4360a7c72c0921b22ab3bc491de7915`. [Guarded CPU receipt](../ext004_preparation/fixture_guarded.json) · [Synthetic checks](../ext004_preparation/check.py)

The affinity-pinned Torch 2.7.1 CPU fixture timed three post-warmup measurements per arm at B24 using a native randomly initialized CNN and synthetic images. The separate medians for teacher block construction and student forward/backward, multiplied by 1,024 steps per method, imply 1,718 seconds for discovery (28.6 minutes). The first measurement implied 1,708 seconds. Conditional transfer-fit estimates across the six choices span 532–811 seconds using the guarded timings. These estimates omit real I/O, teacher capture, Adam, prediction, checkpoint I/O, independent verification, contention and failed trials. Reserve a provisional 1.5–2 CPU-hours for discovery and up to one for conditional transfer, subject to measured first full real job throughput after task release. Log any allocation stop without reducing the correction family or reusing scored groups. Discovery schedules 21,504 updates, 516,096 student-image visits and 344,064 development predictions. The 20 relation arms generate 5,652,480 pair occurrences across all seeds. All detached target blocks together use at most 90 MiB of FP64 Gram payload if retained as full B24×24 blocks, before metadata; one shared FP32 teacher spatial-tap cache for 3,072 rows occupies 2.25 MiB. Wall-time estimates here are engineering projections. [Per-arm measurements](../ext004_preparation/fixture_guarded.json)

At 2,048 images one correct prediction changes per-seed accuracy by 0.0488 percentage points. The discovery critical t is 5.3304. To achieve a simultaneous halfwidth no larger than the one-point materiality margin, the paired sample SD must be at most 0.531 points. No real seed-variance estimate accompanies this preparation. P1 official confirmation remains outside this design; the only possible new-domain corroboration is the prospectively reserved USPS training source. All 60,000 MNIST training items had previous REP enrollment. Every discovery score group is disjoint from the stated prior BANK, BASE, weak-teacher and EXT-006 development and fit groups. No USPS pixels matched the 60,000 canonical MNIST training hashes after the declared transform. Writer and near-duplicate dependence remain unmeasured. [Group ledger and accession digests](../ext004_preparation/components.json)

The input and statistical protocol freeze is `d25f4c9dce449daee73ec499f931cde588fff812`. The first synthetic output is retained. The implementation-only guard revision `221a3921a924d4604c600fbdcac334c7b6c9592a` added source/map/bandwidth and denominator checking before the clean guarded replay. The component ledger SHA-256 (file bytes) is `08d255051956b6303249350702ef02aac1392edbfdef35a522aada39b1c1423c`; the sorted compact JSON membership digest is `bb2e6aa889613cead838701ab4e3d8be64f32d07c7a63bcb0d78674e7dfc5121`. The guarded fixture file SHA-256 is `0e91f11fadccb4eb2b0aa02567bcccdd07b1c09e04a8742878992262d4e41bb8`. These identifiers are content hashes. No digital signature was applied.

To replay the fixture use the project Torch environment from this worktree. Omitting the output option prints the aggregate checks without modifying tracked files.

```powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$r = 'workstreams/quantum_extensions/ext004_preparation'
& $py -B -X utf8 "$r/check.py"
& $py -B -X utf8 scripts/qrkd.py validate
```

For independent custody reconstruction, run `custody.py --artifacts <canonical-artifacts> --usps-archive <verified-usps.bz2> --out <fresh-ledger.json>` and compare both membership and whole-file digests. Use the public *training* archive linked in the protocol. Standard Python HTTPS encountered a local issuer-chain error. The successful download used Windows Invoke-WebRequest with normal certificate verification, then passed the locally retained bytes through the independent MD5 pin and SHA-256 accession. All label tokens were discarded during custody hashing. The official test files and predictions were outside this access. The canonical campaign validator passed all 30 questions and 46 tasks. The author also supplied the registry and bank, so an independent referee should reconstruct membership, correction, derivative checks and confirm that original official slots remain unused. [Earliest fixture receipt](../ext004_preparation/fixture.json)
