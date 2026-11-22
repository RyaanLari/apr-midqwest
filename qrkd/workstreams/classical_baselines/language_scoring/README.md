# CPU scoring for registered language development subsets

This runner loads a native BASE-002 student checkpoint on one CPU core and scores the exact registered next-token owners. Inference uses independent right-padded GPT-2 rows, FP32 whole-vocabulary logits and FP64 token NLL. Each selected context resets positions at its start. A separate oracle reconstructs each window from the tokenized document and calls the public causal model on one unpadded row. It then computes FP64 cross-entropy from complete unshifted vocabulary rows. [Original WikiText-2 audit protocol](protocol.json) · [Current IMDb G2-aware protocol](protocol_g2.json) · [Frozen WikiText-2 request](selection.json)

## Release, source, and row identities

The release reader binds an approved manifest SHA-256 and its selected ID file before inspecting corpus payloads. The source reader validates the separately supplied train and development JSONL bytes against the approved release, checks the original per-split order, and rejects cross-split overlap in physical IDs, source groups or exact canonical content. The CLI accepts the released train and development lanes of WikiText-2, PTB and IMDb. The active adapter uses the corrected WikiText-2 article manifest, the named PTB release, and the reviewed Stanford movie-group IMDb G2 release. The original text-only IMDb v1 evidence is retained for historical comparison.

A selection consists of an ordered list of groups. Each selected group enumerates every released physical document in that group exactly once. For each document, request all causal windows or an ordered subset of exact triples [start, end, first_owned_target]. Coordinates are zero-based, and end is exclusive. Prefix offsets below the first owned target supply context. This preserves repeated context without scoring it twice. A request can choose discontinuous or reversed window order and still score each declared target once. A selected document with no next-token owner remains visible with zero weight. Duplicate group entries, omitted physical group members, duplicate or unresolved windows, and owner overlap are errors. Scoring binds the request bytes, exact selected owner digest, source file, tokenizer and checkpoint SHA-256.

For a registered arbitrary subset, use the select command with --groups-json pointing to the ordered array described above. A scorer request contains the resulting corpus, lane, full window recipe and ordered owner digest in addition to that array. The ordinary score mode accepts a typed native comparative archive through --checkpoint and --checkpoint-sha256. A known terminal model tensor digest can also be supplied with --tensor-sha256. The run records architecture, checkpoint step, executable, dependency versions, Git commit, execution-source hashes and token, window and document aggregates.

## Replay the CPU evaluator packet

Use a writable output path in the assigned worktree and the canonical isolated project Python. The first two commands validate synthetic ownership and the actual three release adapters. The paired audit then reloads the original completed GPU KD and dense R1 checkpoints and compares the two complete development documents against the per-document sums from their GPU receipts. The sparse third article contributes only to the CPU versus isolated-oracle comparison.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$project = 'C:\Users\Ryaan\Desktop\qrkd'
$experiments = 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd'
$scorer = 'workstreams/classical_baselines/language_scoring'
& $py -s -B -X utf8 "$scorer/check.py"
& $py -s -B -X utf8 "$scorer/run.py" --mode verify-releases --project-root $project --output artifacts/base002-dev-score-replay/adapters.json
& $py -s -B -X utf8 "$scorer/run.py" --mode paired-audit --project-root $project --experiments-root $experiments --selection "$scorer/selection.json" --selection-sha256 c7257ba5101ecc0f6b5f85192027e2fd285e7f2cb55cc112cfa1cf9afc3c37a9 --output artifacts/base002-dev-score-replay/pair.json
~~~

The source adapter and row rules are reusable for prospective transfer. A confirmation run still requires a separately approved and immutable protected release with the eligible source groups and exact owners, a frozen checkpoint and comparison protocol, predeclared timing and analysis, independent review, and a specifically authorized protected source reader. This development CLI accepts only train and development source lanes. The packet's evidence concerns scorer reliability and archived development parity.

[CPU scoring report](../reports/BASE-002_D1_LanguageScoring.md) · [Exact raw evidence and custody hashes](evidence.json)

[Current IMDb G2 release and smoke evidence](IMDB_G2.md)
