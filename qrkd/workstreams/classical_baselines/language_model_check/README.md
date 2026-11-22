# SPEC-002 pretrained GPT-2 evaluator check

## Identity and scope

Independent supporting check for A04. Source and comparison protocol D1 is
`protocol.json` at `7d2b48a1a68118b54f316a0efdfe06a70599f928`. The acquisition ran at
`eec00221051cf06eb9fdb1f32103d609ca2f7736`. Loading compatibility and final scoring ran at
`948f3010e748d13dc595ad5694f942b8b7e4867b` against evaluator source
`3894f503089a95ff965d90342ddb8caef4eb6ca2`. Both completed on 2026-11-22 UTC.
The testable claim was agreement of valid-token IDs, counts, per-token NLL
and split-level token-weighted NLL for the frozen SPEC-002 planner and
independent PyTorch scoring on six authentic short train/dev excerpts.

## Checkpoint and inputs

The pinned public Hugging Face revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` contains a
GPT-2 safetensors file with 548,105,171
bytes and SHA-256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. A complete HTTP 200 download
matched the separately fetched official Git LFS pointer. The model folder has
the checkpoint, both public model configs, and the four tokenizer files from
the already verified same-revision language packet. Only official immutable
URLs and the final transport hostname are retained. The public mirror labels
the release MIT. [Official checkpoint and SHA-256](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors) ·
[Raw LFS pointer](https://huggingface.co/openai-community/gpt2/raw/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors)

The local model loaded in eval mode, with 124,439,808
parameters and tied embeddings. Loading diagnostics were all empty. The source
header contains historical causal attention buffers, and the code accepts only
those specific nonpersistent names if a library surfaces an unexpected-key
diagnostic. The runtime used Transformers 4.51.3,
Safetensors 0.5.3, Tokenizers 0.21.4
and Torch 2.7.1+cu118 on CPU, with two intra-op threads and one inter-op.
The Windows virtual environment supplied the package runtime and reported its
base executable in `sys.orig_argv`. All model and tokenizer loads required
local files and set `trust_remote_code=False`.
[GPT-2 documentation for Transformers 4.51.3](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/gpt2)

The data manifest SHA-256 is `a28404a9536be2cc4cee6e390dd6e7e0aac74d76a30fc01837f3cfdea21a50d1`. Each split
contains one predeclared excerpt from each of WikiText-2, PTB and IMDb. The
runner canonicalized line endings and Unicode, byte-pair encoded without
added special tokens, and used the preregistered prefix length after
tokenization. The held-out test partitions and all model updates were outside
this check. Exact IDs and excerpt token counts are recorded in the protocol
and raw evaluation JSON. [Language data packet](../language_sources/README.md)

## Independent reference and results

The evaluator ran SPEC-002 with maximum context 12 tokens including targets,
stride 5, and right-padded rows of width 15. Each row held one document window,
with positions reset at its start. For comparison, independently compute the
owning window from each target's absolute offset, then batch each window alone
without padding. Shift once using `logits[:, :-1]` and `labels[:, 1:]`,
with externally masked duplicate overlap positions. Score direct FP64
`torch.nn.functional.cross_entropy` and verify each window's mean against
Hugging Face's built-in shifted loss. Both pathways used FP32 GPT-2 logits.
The prespecified tolerance was 0.0001
absolute per token and for mean NLL.

| Split | Independent windows | Unique valid targets | Naive overlap count | Total NLL | Mean NLL | Excerpt PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 8 | 54 | 88 | 355.854451889227 | 6.589897257208 | 727.706099501 |
| validation | 5 | 39 | 53 | 216.609032852475 | 5.554077765448 | 258.288651928 |

The maximum absolute per-token NLL difference from independent PyTorch was
3.197e-14
in both splits. The largest built-in HF mean NLL difference from PyTorch was
8.211e-6.
Changing all masked padding IDs from EOS 50256 to 0 left the per-token NLL
values unchanged. All 93 scored target identities and counts agreed. The
results come from deterministic excerpts and carry no training-seed or
sampling interval. Two-document packed attention was checked on the
earlier synthetic fixture. This actual-model adapter used isolated windows
and supplies no observation of a packed model forward.

## Timing, retention and replay

The complete checkpoint transfer took 313.235 seconds.
While the file handle was open, Windows directory listing reported zero
length, although a read handle showed it was growing. A supplemental 1 MiB
range probe returned HTTP 206 in 0.517 seconds and matched the complete
file prefix byte for byte. Acquisition needed one full GET. Model and
tokenizer load took 4.262 seconds. The
evaluation pipeline took 17.689 wall seconds
and 22.547 CPU seconds including imports and
model integrity checks. Peak memory was unmeasured. Transformers logged that
it selected the default causal language model loss because the config's
`loss_type` was unset. The PyTorch shifted-loss check independently
verified that path in this run.

The verified checkpoint directory is
`C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model`.
The scoring JSON is
`C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\spec002-gpt2-eval-20261122T051033Z\evaluation.json`,
SHA-256 `0d861e8c54f46cc7cc77492544b7263ec9eef576566320589f7e268b42a48d19`.
All three artifact directories are closed to writes. [Full SHA-256 inventory](evidence.json)

Run from the repository root, using fresh output directories when replaying.
The checkpoint acquisition command contacts the pinned public repository.
The evaluation command loads offline. The evaluator Git object at
`3894f503089a95ff965d90342ddb8caef4eb6ca2` must be available for the independent check.

```powershell
$code = 'workstreams/classical_baselines/language_model_check'
$data = 'artifacts/spec002-language-sources-20261122T045645Z'
$checkpoint = 'artifacts/spec002-gpt2-checkpoint-20261122T050508Z'
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$sourcePy = 'C:\Users\Ryaan\.conda\envs\ece313\python.exe'
& $sourcePy -X utf8 "$code/acquire.py" 'artifacts/spec002-gpt2-checkpoint-replay' --language-artifact $data
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:RAYON_NUM_THREADS = '1'
& $py -s -B -X utf8 "$code/evaluate.py" --acquisition $checkpoint --language-artifact $data --output 'artifacts/spec002-gpt2-eval-replay'
```

The model directory is a frozen public base for a separately authorized
language pilot. The source audit leaves authors' checkpoint bytes and
evaluation settings unverified. These results support the scoped A04
implementation check. A05 reproduction and real-corpus model quality
remain open.
