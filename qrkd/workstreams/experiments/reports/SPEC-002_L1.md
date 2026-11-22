# SPEC-002 L1 — Language evaluation semantics

Dated 2026-11-21 America/Chicago and 2026-11-22 UTC. The experiments workstream implemented the evaluator delegated by the coordinator for the reproduction task SPEC-002 and question A04. Two model-free CPU runs passed all 13 known-answer cases and produced identical numerical output. Independent review is pending.

## Source and method

The frozen [SPEC-002-v1 protocol](../../../research/protocols/SPEC-002-v1.json) and [reference implementation](../../../src/qrkd/language_eval.py) were committed at `3894f503089a95ff965d90342ddb8caef4eb6ca2` before either run. Protocol SHA-256 at execution was `9cc1e535297a81222126fabfeb6b94e4f8533bec3130882d89634e9d27fda57d`. The [source audit](../../../research/specifications/source_audit/SRC-001-S1.md) distinguishes the original `S01-arxiv2508.13054v1` and indexed revised manuscript `S02-index-bc5f6bd8`. It leaves author tokenizer revisions, split hashes, masking, shifting, and denominator details unresolved.

The evaluator starts from unshifted logits and uses the preceding position’s distribution for each eligible target. Targets carry document IDs and absolute token offsets so overlapped windows and uneven batches cannot change coverage. Every packed window gets its own causal attention block and position sequence. The explicit unpacked mode serves adapters that cannot enforce those blocks. The corpus audit checks pinned membership, exact duplicates and source-group overlap across all supplied splits. It records the tokenizer revision, vocabulary and file hashes with the evaluated token arrays and target identities. No real corpus, model checkpoint, or final holdout was involved.

## Results

| Known answer | Observed |
| --- | --- |
| Uneven one- and three-token batches | 4 valid tokens and 4.852030263919617 total NLL |
| PPL computed once after token-weighted aggregation | 3.363585661014858, matching the fourth root of 128 |
| Same target set in one packed row | Same total NLL and PPL |
| Macro mean across two teacher-normalized corpus ratios | 2.5 for ratios 2 and 3 |
| Raw numerical result | Equal SHA-256 in both processes |

Averaging the two batch perplexities would yield 3 on the uneven fixture. The toy context-sensitive model preserves the second document’s probability at 0.5 when its first document is perturbed under block attention. A global causal mask changes that probability between 0.25 and 0.5. The fixture suite also checks boundary and padding exclusion, explicit BOS/EOS and PAD aliasing, every legal tested stride and tail, and rejection of missing or duplicate targets and cross-split leakage. Numerical comparisons use a frozen absolute tolerance of `1e-12`.

The paper-style optional aggregate takes the arithmetic mean of the corresponding student-to-teacher corpus PPL ratios. The primary evaluator reports each corpus’s total NLL, count, mean NLL and PPL. The aggregate function preserves the source arithmetic without imputing how the authors produced the per-corpus PPLs.

## Execution and handoff

Both runs exited 0 under CPython 3.11.5 in the project environment. Primary fixture execution used 0.046 s wall, 0.047 s process CPU and 25,264,128 bytes peak working set. Replay used 0.132 s wall, 0.094 s process CPU and 25,088,000 bytes. Wall and CPU durations start after imports. No protocol deviations were required. The 46-test focused campaign, numerical, instrumentation and evaluator suite also passed.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -B -X utf8 workstreams/experiments/check_language_eval.py --output artifacts/spec-002-l1-review
```

Expected `metrics.json` SHA-256 is `39fadde61aa58ccacbc2a26e80b22e119177235e53510d25f77616ce94582728` under the recorded Windows runtime. The [evidence index](../../../research/evidence/SPEC-002_L1.json) links the [primary](../../../artifacts/spec-002-l1-known-answers/manifest.json) and [replay](../../../artifacts/spec-002-l1-replay/manifest.json) with file digests. All eight raw hashes match the canonical copies. No processes remain active.

A04 remains open for independent arithmetic and mask review, real corpus/tokenizer manifests, and verification that the chosen model honors the supplied attention and target mapping. EVAL-001 and TRAIN-001 can use the reference after their dependencies are satisfied.
