# SPEC-002 public language input packet

Supporting evidence for A04. The source loader and independently derived fixture
were first committed before retrieval in `1a27b7c00babd9aba231d7646e0fa0dde4328052`.
The final reader and analysis code ran from clean commit
`6c469699aa2d73ad3dc3661dffd6cd90c8d57e9a` on 2026-11-22 UTC. This packet uses public
training and development text for a prospective pilot. The author dataset
editions, tokenizer revision and reported scoring path remain unresolved
under A01-5. [Accepted QRKD source map](../../../research/specifications/source_audit/SRC-001-S1.md)

## Corpus and tokenizer identities

| Input | Pinned distribution | Published split and pilot interpretation |
| --- | --- | --- |
| WikiText-2 raw v1 | Salesforce/wikitext, raw-v1 Parquet revision `b08601e04326c79dfdd32d625aee71d232d685c3` | Preserve published train and validation. Group lines into spans at single-equals article headings. The 36,718 and 3,760 source rows produce 629 and 60 heading spans. The first blank transport row is omitted in each split. Use released heading boundaries for this pilot. [Salesforce release](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) |
| PTB words | Zaremba LSTM public benchmark mirror, `76870253cfca069477f06b7056af87f98490b6eb`, files `ptb.train.txt` and `ptb.valid.txt` | This is the preprocessed Mikolov-style word-level benchmark, with line/sentence boundaries and existing vocabulary substitutions. Preserve spaces and the text of `<unk>` as provided. Strip line terminators for each document. The mirror train and valid line counts are 42,068 and 3,370 before filtering. [Mikolov release page](https://www.fit.vut.cz/person/imikolov/public/rnnlm/) · [Zaremba benchmark](https://github.com/wojzaremba/lstm/tree/76870253cfca069477f06b7056af87f98490b6eb) |
| IMDb | Maas et al. ACL IMDb v1.0 via `stanfordnlp/imdb:plain_text` revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` | Original 25,000 labeled train and 25,000 labeled test reviews from disjoint movie sets, plus 50,000 unlabeled reviews. One raw review is one document. The source has no official development split. The pilot deterministically places ~10% of the labeled training partition in development using text hashes. Sentiment labels serve only to verify the original train distribution. The Parquet provides no movie IDs, so movie separation within the pilot's two partitions is unverified. [Maas et al. §4.3.2](https://aclanthology.org/P11-1015.pdf) · [Pinned mirror card](https://huggingface.co/datasets/stanfordnlp/imdb/blob/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/README.md) |
| GPT-2 tokenizer | `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` | Offline byte-level BPE, 50,257 vocabulary entries and 50,000 merges. SHA-256s for tokenizer JSON, tokenizer config, vocab and merges are in the artifact manifest. The tokenizer JSON was cross-checked against the separate vocabulary and merges. No implicit BOS or EOS or prefix space in the pilot. If an adapter pads with the wrapper's EOS ID 50256, eligibility follows position/segment masks. [Pinned tokenizer distribution](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) |

Merity et al. Table 1 reports 600/60/60 WikiText-2 articles. Applying the
heading convention to the released raw Parquet produced 629/60 independent
spans. Hsiao and Dutta §2.1 also report 629 WikiText-2 training spans using
single-equals heading boundaries. Document identity here is a split and a
transport-row anchor. No extra source knowledge was used to merge spans to
match the paper's article count. The same Merity table lists 929,590 and
73,761 legacy PTB tokens. Counting the pinned mirror's whitespace words plus
one end marker per line gives 929,589 and 73,760. The original word-count
offset is unresolved. Neither legacy count is a GPT-2 token count.
[Merity et al. Table 1](https://arxiv.org/pdf/1609.07843) ·
[Hsiao and Dutta §2.1](https://aclanthology.org/2025.babylm-main.9.pdf)

Each transport URL was accessed publicly without credentials. The pinned WikiText
card identifies CC BY-SA 3.0 and GFDL. The PTB mirror carries a repository-level
Apache 2.0 license file. The original Penn Treebank has LDC licensing, so text
redistribution rights remain unverified. The IMDb mirror labels its license
“other” and the original release is publicly offered as a research benchmark.
The GPT-2 mirror identifies MIT and the original OpenAI repository publishes a
modified MIT notice. Raw corpora and derived text are in ignored local artifacts.
[Pinned WikiText card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) ·
[PTB mirror license](https://github.com/wojzaremba/lstm/blob/76870253cfca069477f06b7056af87f98490b6eb/LICENSE) ·
[LDC Treebank entry](https://catalog.ldc.upenn.edu/LDC99T42) ·
[Maas dataset release](https://nlp.stanford.edu/~amaas/data/sentiment/) ·
[GPT-2 original notice](https://github.com/openai/gpt-2/blob/master/LICENSE)

## Duplicate audit and partition boundaries

The audit records exact UTF-8 text hashes and a separate grouping key using
NFC normalization, case folding and whitespace collapse. Keep source
within-split duplicates in the export. For a normalized cross-split match,
leave validation untouched and omit the matching training records. Every
source byte is retained in the raw files. The IMDb development rule assigns a
document to development when its first 16 normalized-content SHA-256 hex
characters interpreted as an integer give remainder zero modulo ten. Identical
normalized IMDb text therefore goes to the same partition.

| Dataset | Source-derived train / dev records | Cross-split normalized groups | Train omitted | Prepared train / dev records |
| --- | ---: | ---: | ---: | ---: |
| wikitext2 | 629 / 60 | 0 | 0 | 629 / 60 |
| ptb | 42068 / 3370 | 78 | 627 | 41441 / 3370 |
| imdb | 22539 / 2461 | 0 | 0 | 22539 / 2461 |

In PTB, the 78 shared keys account for 627 train lines and 85 validation
lines. All 78 are exact matches on the preserved UTF-8 document strings.
The remaining exact and canonical duplicate policy for a training or
evaluation adapter belongs to the run protocol. The reference evaluator can
further deduplicate same-split canonical exact duplicates. Training and
development counts here are document records before that additional
evaluator step. Near-duplicate, movie-level and final-holdout overlap
checks remain unverified. The three published test shards and IMDb
unsupervised shard were excluded from both downloading and analysis. This
is a train/dev access boundary for this packet.

## Hand-enumerated boundary fixture

Document A has seven tokens and B has three. A window holds at most four
tokens including targets. The stride introduces at most two new targets per
window. Windows occupy two packed rows of width eight. Offsets are zero-based.

| Packed row | Segments in order | Scored offsets | Logit positions |
| --- | --- | --- | --- |
| 0 | A[0–3], A[2–5] | A[1,2,3,4,5] | 0,1,2,5,6 |
| 1 | A[3–6], B[0–2], one pad | A[6], B[1,2] | 2,4,5 |

A[2] and A[3] occur in earlier and overlapping windows, and only their first
target occurrences score. B[0] has a new document boundary and no predecessor.
The packer also resets positions at each segment, blocks all cross-segment
attention and masks the right pad. The eight manually chosen probabilities
are powers of two with negative log2 values 1,2,3,4,5,6,1,1. Total NLL is
23 ln 2, token mean is (23/8) ln 2, and PPL is 2^(23/8).

The cross-check on evaluator commit `3894f503089a95ff965d90342ddb8caef4eb6ca2`
agreed with all token identities, prediction positions, block mask entries and
the aggregate to absolute tolerance 1e-12. It rejected missing or duplicated
targets. Non-scored logits were NaNs to exercise masking. Observed values were
15.94238515287874 total NLL, 8 valid tokens, 1.9927981441098426 mean NLL and
7.336032345637369 PPL. Offline tokenizers 0.21.4 re-encoded a known phrase
to IDs `[15496, 11, 995, 0]` and one authentic document per corpus per split.
The raw check records example token ID sequence hashes without quoting corpus
text. [Fixture](boundary_fixture.json) · [Cross-check](crosscheck.py)

## Retention and replay

The final directory `C:\Users\Ryaan\.codex\worktrees\qrkd-classical-baselines\qrkd\artifacts\spec002-language-sources-20261122T045645Z` is closed to writes. The inventory gives
SHA-256s and sizes for the 26 files including the source response bytes,
prepared JSONL, manifest and cross-check. The original strict count
assertions are preserved with their failed runs. The first flagged WikiText's
document count, and the second flagged the legacy PTB word count. The final
run rehashed and reused the original successful transfers. [Evidence inventory](evidence.json)

The manifest inventories each corpus by short name `wikitext2`, `ptb`, or
`imdb`. `iter_documents(artifact_directory, corpus, "train")` and
`iter_documents(artifact_directory, corpus, "dev")` verify and stream the
manifest's JSONL. Each record has `document_id`, a normalized-content
`source_group`, `split` and `text`. Exported dev records use the evaluator's
`validation` split label. Read model text through the evaluator's
`canonical_text` before tokenization and supply tokens only for the audited
eligible rows. The tokenizer is loadable offline from
`prepared/gpt2-tokenizer/tokenizer.json`. The source scripts also support a
fresh pinned retrieval and a hash-verified offline replay. Use fresh destinations.

```powershell
$py = 'C:\Users\Ryaan\.conda\envs\ece313\python.exe'
$src = 'workstreams/classical_baselines/language_sources'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:RAYON_NUM_THREADS = '1'
& $py -X utf8 "$src/sources.py" 'artifacts/spec002-language-sources-replay'
& $py -X utf8 "$src/sources.py" 'artifacts/spec002-language-sources-offline-replay' --reuse-raw 'artifacts/spec002-language-sources-20261122T045645Z'
& $py -X utf8 "$src/crosscheck.py" --artifact 'artifacts/spec002-language-sources-20261122T045645Z' --output 'artifacts/spec002-language-sources-replay/crosscheck.json'
```

The replay interpreter used Python 3.11.11 with PyArrow 24.0.0 and one
processing thread. To include tokenizer replay, add `--check-tokenizer` and
make `tokenizers==0.21.4` available to the interpreter. This run installed it
with pip `--no-deps --only-binary=:all: --target <worktree-local-directory>`
and passed its location via `PYTHONPATH`. No model weights, training step,
or real-corpus PPL measurements are included. The evidence supports the
two-document arithmetic and local development readiness. The owning SPEC-002
worker and reviewer still control protocol acceptance.
