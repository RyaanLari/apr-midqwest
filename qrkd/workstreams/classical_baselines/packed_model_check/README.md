# EVAL-001 packed-attention check with pretrained GPT-2

## Scope and inputs

This packet supports the A04 model-facing validation. It uses the verified
public `openai-community/gpt2` checkpoint at `607a30d783dfa663caf39e06633721c8d4cfcd7e`,
with SHA-256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. The input documents were
the same six train/development examples and 93 targets fixed for the prior
isolated GPT-2 test. The accepted SPEC-002 evaluator source bytes had digest
`2689502e5dd28b28dfa381ce78bf78104d5aa68de4e1e97b34610f31d3ddde13`. Runs were on two CPU
intra-op threads on 2026-11-22 UTC. Test shards and model training were outside
the input contract. [Checkpoint and previous isolated comparison](../language_model_check/README.md)

The comparison used a 12-token context and stride 5, with rows of length 39
containing whole windows. A window's attention and positions reset at its
boundary even when adjacent windows came from overlapping parts of the same
document. The independent reference ran the stock top-level Hugging Face
model once per unpadded window. It used FP64 PyTorch cross-entropy on the
once-shifted, independently selected active logits. Both modes were also
checked through `score_plan` against the exact target count and aggregate NLL.
[Original FP32 protocol](protocol.json) · [Separate FP64 protocol](protocol_fp64.json)

## Executable model interface

`qrkd.language_model_eval.row_logits(model, row, execution="segmented")`
returns unshifted logits of shape `[row width, vocabulary]`.
`score_plan(model, plan, execution="segmented")` returns token-weighted
SPEC-002 NLL and perplexity with exact target accounting.
The caller puts the model in eval mode. The default is suitable for REP-002
under the normal GPT-2 forward contract. It calls the stock model separately
for each window with supplied position IDs, so each forward's context is
isolated by construction.

In Transformers 4.51.3, the public `GPT2Model.forward` flattens its attention
mask with `.view(batch_size, -1)`. The observed top-level eager test rejected
the genuine `[1, 39, 39]` query-key mask with a `39` versus `1521` length
mismatch. A supported `[1, 39]` padding mask left causal access to previous
segments. This actual swap in the public mask is the negative control.
[Pinned Hugging Face mask preparation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/gpt2/modeling_gpt2.py#L824)

The explicit `execution="packed"` adapter runs the same stock GPT-2 embedding
and transformer modules with segment-local position IDs. It passes a
broadcastable `[1, 1, 39, 39]` additive mask into each stock eager block.
Allowed active keys have the same segment ID and occur at or before the query.
Forbidden cells have negative infinity. Pad states are erased before and after
each block. A private pad-only diagonal keeps softmax finite and pad logits
are zeroed. Active queries cannot use padded keys. This packed path uses one
packed forward with no hooks or model mutation. It requires the stock GPT-2
class, CPU FP64, single-device eager self-attention and no autocast.
[Pinned Hugging Face eager attention](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/gpt2/modeling_gpt2.py#L115) ·
[Model adapter](../../../src/qrkd/language_model_eval.py)

## Frozen FP32 attempt

The FP32 gate failed on train under its prespecified absolute tolerance
`2e-4`. The diagnostic rerun found a maximum difference of
`3.96728515625e-4` across active logits in zero-based packed row 2. Both
segments in that row were overlapping windows of the same WikiText-2
document. The maximum scored NLL difference was `7.36619224977e-5`,
within the frozen NLL tolerance. The original run stopped before validation.

A train-only diagnostic confirmed zero change in guarded logits after
perturbing previous-document tokens, an in-window future token, and pad IDs.
The wrong padding-only mask produced a maximum later-logit change of 14.5235
after mutating the prior document and a maximum owned-token NLL error of
13.1841. This preserves the failed FP32 all-logit comparison and the
distinction from a cross-document attention error. The first run and
diagnostic transcript are both in the tracked artifact inventory.

## High-precision result

The separate FP64 run used the same checkpoint under exact promotion of its
serialized FP32 weights and a newly frozen `1e-9` absolute tolerance.
It retained the same model geometry, examples, threshold for wrong-mask
detection, and overlap ownership.

| Split | Packed rows | Isolated windows | Owned targets | Max active logit error | Max token NLL error | Wrong-mask cross-doc logit change | Wrong-mask NLL error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3 | 8 | 54 | 1.563e-13 | 5.862e-14 | 14.5236 | 13.1841 |
| validation | 2 | 5 | 39 | 1.279e-13 | 2.576e-14 | 28.8002 | 5.5582 |

In both splits, all guarded logits were bitwise unchanged after the
neighboring-document, in-window future, and padded-ID perturbations.
The future-token mutation changed its own position by at least 9.01 logit
units, so the test was sensitive to the mutation. In train, the largest
FP64 packed/isolated logit difference occurred at row 0, position 22,
segment-local position 10, and vocabulary ID 24280. In validation it
occurred at row 0, position 19, local position 7, and vocabulary ID 41080.
Those differences were approximately `1e-13`. This pattern and the
zero-change controls are consistent with the FP32 comparison being sensitive
to shape-dependent rounding. The verified packed scope remains FP64.
The task run does not establish a runtime advantage or generalize to other
model classes, attention implementations, precisions or devices.

All 17 language evaluator and adapter unit tests passed after the final
change. The FP64 execution used 20.706 wall seconds
and 27.344 CPU seconds including verification and
model loading. Peak memory was unmeasured.

## Replay and retention

Frozen executable refs are `0144118ac6b8171a4f7477e946729df6423230d4`
for FP32 and `0901a483e211a3ffc7b841745e7df0a00373510f` for FP64.
The thresholds are preserved in each committed protocol. Outputs were closed
to writes and SHA-256 hashed. [Artifact index, locations and hashes](evidence.json)

From the FP64 executable checkout and pinned canonical Python environment,
use a new artifact directory. Run the same command from the original FP32
ref to replay its original gate.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
& $py -s -B -X utf8 -m unittest discover -s tests -p 'test_language*.py'
& $py -s -B -X utf8 workstreams/classical_baselines/packed_model_check/run.py --acquisition 'artifacts/spec002-gpt2-checkpoint-20261122T050508Z' --language-artifact 'artifacts/spec002-language-sources-20261122T045645Z' --output 'artifacts/eval001-gpt2-packed-replay'
```

Pending independent review. REP-002 may use the pinned public checkpoint and
native segmented adapter as an evaluation input after coordinator integration.
