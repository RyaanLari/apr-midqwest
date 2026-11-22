# TRAIN-001 language integration | CPU verification and GPU-role handoff

**2026-11-22 UTC.** The retained-fixture tests exercised a six-layer student with a frozen teacher on train-only text, including dropout, AdamW, CE, output KD, distance/angle RKD and revised two-repetition QRKD. The CLI validates pinned model, tokenizer and training-corpus hashes locally. A separate preflight succeeded on the retained WikiText-2 training source and public GPT-2 acquisition. The new runner's production GPU execution remains for the experiments role. [Evidence and raw locations](EVIDENCE.json) · [Configuration](g1_diagnostic.json) · [API](../../../src/qrkd/language_training.py) · [CLI](../../../scripts/run_language_distillation.py)

## Data and objective

One document window occupies each physical row. The training index stores document IDs, canonical-content digests while indexing, and seek offsets. It keeps the lexicographically first ID for a same-split duplicate, drops blank texts, shuffles the sorted document IDs independently by (configured seed, epoch) when enabled, and caches at most one tokenized document. The largest single source document sets the tokenization memory bound. The pinned training JSONL, tokenizer and teacher hashes bind the run identity. The training loop reads no evaluation split.

Window ends follow SPEC-002. For a noninitial window the preceding end is its first owned target. Position t predicts token t+1 only when the latter belongs to this document window. Overlap prefixes and right padding are excluded using a separate mask, which permits a real token equal in value to the pad ID. Tiled output heads always see the full vocabulary, with the same selected hidden positions on both sides. Microbatches accumulate summed CE and temperature-squared teacher-to-student KL divided by the logical batch's total valid-token count. The step journal includes the count and both unweighted sums. The CE aggregate is training NLL. Held-out scoring follows the separate frozen EVAL-001 path.

The first logical row supplies the relational terms across microbatch layouts. Shared token keys include sample/window ID, document ID, absolute document offset and token ID. The adapter reduces each whole token to 32 ordered bin means. The G1 four token offsets are used when distinct and eligible, with evenly spaced owned predictors for shorter eligible spans. Directed repeated pairs and two possible ordered triples are recorded in the journal. On short tails, pairs/triples that lack endpoints are omitted; the distance term requires at least two distinct pairs. A relation-only batch with no eligible active tuple performs no optimizer update. Each active coefficient is applied once. S01 fidelity r=1, S02 fidelity r=2 and first-wire HS r=1 use the validated `dense.KernelSpec` backend. The scoped fixture below exercised S02 r=2. These are explicit semantic and reduction choices where author behavior is unknown.

## Verification

| Check | Observed result |
| --- | --- |
| Exact coverage and deduplication | 46 distinct owned targets across 16 windows and two fixture epochs. One duplicate and one blank document excluded. |
| Masked CE/KD parity | Five explicit target positions across unequal document windows. Largest absolute loss/gradient discrepancy 1.78×10⁻¹⁵ in float64. Both signs of a perturbation on masked head-input rows left valid objectives and gradients invariant. Excluded head-input adjoints were exactly zero. |
| Unequal microbatches | Two rows contributed 6 and 2 tokens. The direct untiled CE/KD SGD update matched accumulation with physical B=1 and B=2 to 4.66×10⁻⁹ and 7.46×10⁻⁹ maximum parameter error. Enabling all five terms gave identical semantic plans and maximum parameter difference 3.73×10⁻⁹ across physical batch sizes. |
| Loss ablations | From the same initialization, omitting CE, KD, distance, angle and fidelity changed last-MLP SGD update norms by 0.03904, 0.002297, 0.01066, 0.02241 and 0.01025 respectively. Each full-minus-omitted update agreed with its isolated update to 1.87×10⁻⁹ componentwise. |
| Restart | Six uninterrupted AdamW steps versus two steps plus four resumed steps produced identical student weights, optimizer moments, RNG states, scaler, cursor, objective totals and semantic step data. All six updates applied. The teacher state was identical before and after each run. The run owned 35 targets and accumulated NLL 88.1783564 and temperature-scaled KL 1.35483934. |
| Crash-tail recovery and incompatible resume | A simulated uncommitted journal tail survived an attempted resume with a different learning rate. A compatible resume removed it and restored the committed trajectory. |
| Local source identity | CLI `--check-inputs` verified the model weight/config/tokenizer against the pinned acquisition and the WikiText-2 training JSONL against the retained corpus manifest. Full model weights were hashed, with no model training in this preflight. |

The main four tests ran for 7.72 seconds internally on a single CPU thread. The incremental microbatch test ran for 1.68 seconds. The tests used Torch 2.7.1+cu118 on CPU, Transformers 4.51.3 and Python 3.11.5. Metrics came from tiny synthetic text/models. They establish scoped numerical and resume behavior. They do not measure language-model generalization, real GPU performance or learning gain.

## Segments and recovery

`--stop-step` sets the absolute number of logical optimizer attempts since initialization. End-of-corpus can finish a run earlier. The same model/optimizer/plan/precision identity is required to resume. The step record distinguishes successful optimizer updates from skipped updates such as an AMP overflow. A checkpoint contains the student, optimizer, gradient scaler, Python/NumPy/Torch and device RNG state, next document/window cursor, cumulative numerators/denominators and the committed event-log byte offset. The writer holds an OS file lock; a temporary checkpoint is flushed and replaced atomically after the journal is flushed. Restart recovers the last committed boundary and truncates a stale journal tail. The deterministic CPU restart test concerns the recorded environment. Long-run GPU numerical repeatability and power-loss filesystem behavior were not measured.

A frozen preset provides B=4, physical B=4, 512 tokens per row, stride 511, tile 128, random 6×384/6-head GPT-2 student, AdamW 5e-5, T=2 and CE/KD/QRKD weights 1/0.5/0.1. The experiments role may register other weights or physical batch sizes in a new run config. Preserve identical paired data plans between methods, and determine the permitted budget under the assigned reproduction protocol before GPU execution.

```powershell
$python = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$model = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model'
$language = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-language-sources-20261122T045645Z'
$config = 'workstreams/quantum_extensions/train_language/g1_diagnostic.json'
& $python -B -X utf8 scripts/run_language_distillation.py --config $config --model $model --language $language --check-inputs
& $python -B -X utf8 tests/test_language_training_segment.py --output artifacts/TRAIN-001-L1-replay
& $python -B -X utf8 tests/test_language_training_microbatch.py --new-output artifacts/TRAIN-001-L1-MICRO-replay
```

For an authorized GPU segment, pass the same config/model/language paths plus `--device cuda --output <run-directory> --stop-step <absolute-bound> --checkpoint-every <interval>`. To extend that run add `--resume` and supply the next absolute stop. Local source and runtime versions are included in the checkpoint identity. The locked corpus files support WikiText-2 or PTB as separate runs. Primary code commit `5d63b1d6af802a445e7c4c54f36e1988239398ed`, clean main fixture commit `9b50b70ce243e0aeef4cafebfc06fd7fb3a3e00e`, additional microbatch fixture commit `2922d9ca37db41c56cdd0b85cc712411e9096116`. All five tests passed on their first execution. The experiments producer owns the canonical TRAIN-001 integration and review request.
