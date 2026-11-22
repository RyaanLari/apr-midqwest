# Current IMDb G2 adapter and bounded smoke replay

The active scorer rejects IMDb text-only v1 and uses the accepted Stanford movie/content G2 release at the canonical project's artifacts/proto001-imdb-movie-groups-v2/ledger. The release manifest and train/development sources are authenticated separately. Every exposed physical row is listed, in order, in the score-free custody output with canonical-text and tokenizer digests. The old release is read only by the explicitly historical metadata comparison and is retained in the original CPU packet. [Correction report](../reports/BASE-002_D1_ImdbG2Scoring.md) · [Raw evidence index](imdb_g2_evidence.json)

The source-only checker resolves the one-window smoke request independently of model output. It validates all exposed G2 train/development IDs, cross-lane separation, and old/new overlap. The normal CPU score command then loads the pinned archived ordinary-KD student from the first WikiText-2 pair. The checkpoint is a native real fit result from another corpus. The smoke validates the G2 scorer path and makes no adaptation or transfer-quality claim.

~~~powershell
$project = 'C:\Users\Ryaan\Desktop\qrkd'
$py = Join-Path $project '.venv\Scripts\python.exe'
$scorer = 'workstreams/classical_baselines/language_scoring'
$out = 'artifacts/base002-imdb-g2-replay'
$checkpoint = 'C:\Users\Ryaan\.codex\worktrees\qrkd-experiments\qrkd\artifacts\rep001-base002-v2-interleave-02\language-c01\trial\trial__development__ordinary_kd__s0__104729\student.latest.pt'
& $py -s -B -X utf8 "$scorer/check_imdb_g2.py" --project-root $project --output "$out/source-custody.json" --groups-output "$out/source-only-smoke-groups.json"
& $py -s -B -X utf8 "$scorer/run.py" --mode verify-releases --project-root $project --output "$out/current-three-release-adapters.json"
& $py -s -B -X utf8 "$scorer/run.py" --mode score --project-root $project --corpus imdb --lane dev --selection "$scorer/imdb_g2_selection.json" --selection-sha256 77517fb3b68adcd4fda1e541250f830ba189d8e8c7fdb09e5b7fc0d6b4cf1435 --checkpoint $checkpoint --checkpoint-sha256 a49c88b0d6b06d426395b3c1f4d0a7663a4dc76d68a8f9d59cd2af3ffd3bac43 --tensor-sha256 d3d24111eaa6c4bde0a06b8a39be17cabefda29f2cc59f5e5f0d81dfe36930ec --output "$out/archived-kd-development-smoke.json"
~~~

The release shim supports the selected canonical G2 train and development feeds. Full-corpus or protected-lane service requires a separately authorized and audited source release and an explicit execution mode.
