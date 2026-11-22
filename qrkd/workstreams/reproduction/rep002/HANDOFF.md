# REP-002-L1 training handoff

The preparation packet is for the experiments and independent reviewer roles. REP-002 scientific execution still requires the REP-001 dependency, independent preregistration decision and coordinator device allocation. The full-dose registration is commit b1f1e6ccd88e5ed2d258f5b4d7e474d9b374f82e. The frozen recipe covers 165 three-epoch fits and three shared teacher endpoints. The protocol explains edition mapping, task weights, temperature, student initialization, feature repair, document custody and the 18-comparison family. [Protocol](../../../research/protocols/REP-002-L1.md) · [Configuration](../../../configs/experiments/rep002_language_l1.json)

## Preparation and visibility

Run the commands below from a clean campaign checkout with the project interpreter, using a fresh ignored output and an explicit canonical artifact root. The preparation reads official training and development partitions. Each alias row retains physical ID, source group, exact-text digest, representative, owned targets and zero-target reason. The census excludes text and logit values from its stored records. [Census](census.json) · [Seed schedules](registered_plans.json)

```powershell
$canonical = 'C:/Users/Ryaan/Desktop/qrkd'
$python = "$canonical/.venv/Scripts/python.exe"
$queue = 'artifacts/rep002-l1-execution'
& $python -s -B workstreams/reproduction/rep002/recipe.py --emit $queue
& $python -s -B workstreams/reproduction/rep002/prepare.py --canonical $canonical --output artifacts/rep002-l1-replay
& $python -s -B workstreams/reproduction/rep002/dispatch.py --canonical $canonical --output $queue
```

After the launch gates, experiments can add `--advance --device cuda` to the status command once per segment. Each call initializes or resumes the first incomplete registered run, advances by at most 128 attempted AdamW updates, commits every 64 and records cumulative progress. The dispatcher holds a root lock and the underlying trainer holds a per-fit lock. Use the same experiment checkout, device, dependency versions, ordered source hashes and queue path across rolling windows. Wait for a checkpoint at a bounded administrative interleave where feasible. If interrupted mid-segment, the next call resumes the previous durable checkpoint with saved optimizer, scaler, CPU/GPU RNG and cursor. It archives incomplete atomic writes and stale journal bytes before rollback. A nonempty journal without any saved checkpoint requires investigation. Never reuse a damaged output as a fresh run. Charge all failed/replayed work.

No 480-minute boundary changes the three-epoch target. The final receipt verifies every realized window key in order against the linked schedule, training membership, token count, initialization, and applied/attempted update counts. Missing/damaged endpoints or bad coverage keep the complete-panel custody gate closed. The inline language evaluator accepts a named corpus, a known development digest and a verified student directory, or the common teacher. Run one instance per registered complete fit and one teacher per domain, using the same inference device. FP32 model evaluation and FP64 NLL accumulation use independent causal windows and complete vocabulary.

```powershell
& $python -s -B workstreams/reproduction/rep002/development.py --canonical $canonical --corpus wikitext2 --output "$queue/wikitext2-teacher-dev.json"
& $python -s -B workstreams/reproduction/rep002/development.py --canonical $canonical --corpus wikitext2 --fit "$queue/fits/rep002-l1-wikitext2-kd-872101" --output "$queue/wikitext2-kd-872101-dev.json"
& $python -s -B workstreams/reproduction/rep002/panel.py --output $queue --receipt "$queue/pre-custody-panel.json"
```

The final command rehashes all 165 source checkpoints and requests no protected read. The custodian must separately authorize any future eligible REP-only evaluation. Treat stopped, censored and incomplete fits as retained development progress only. One cannot substitute the first seed, a completed corpus or a comparative-development model in the signed panel. [Full-cohort gate](panel.py)

The analysis command reads a JSON list of 165 records with corpus, arm, integer seed, NLL sum, positive owned-target denominator and shared owned-key digest. `tables.py` accepts the same student list plus the three common teacher records and an explicit population name. Use separate inputs for distinct physical and unique-text populations. The output maps the four paper tables to local rows, preserves the reported scores and shows per-seed PPL, arithmetic average, normalized gap and gain. [Analysis](analysis.py) · [Source tables](source_tables.json)

## Artifact locations

The producer's raw directory is `C:/Users/Ryaan/.codex/worktrees/qrkd-reproduction/qrkd/artifacts/rep002-p1-prep-20261122`. The portable 165-config manifest is `portable/queue.json`, SHA-256 `b0e94d13634c5312e65b0896e4a248682893aea4aff6996dcc5bf8ad1cf39408`. The original census recorded a manifest tied to the producer's pre-normalization Windows source-file line endings. Its SHA-256 is `3900f0d1ec52f82a3fd501a4e1f20a947233ff45aa00501147f14677d9ef46c7`. Both manifests contain identical 165 configuration hashes, order, model specification and teacher endpoint list. The portable manifest binds the LF Git blob. Reproduction inputs and numerical results are unaffected. [Portable seal](seal.py)

The raw CPU replay suite, initial FP32 discrepancy, binary64 scorer fixture, and resource sources accompany the report. Earlier GTX 1650 probes are relevant for capacity only. Deployment on the actual reproduction device must validate a prospective same-device deterministic restart before interpreting exact CUDA replay as observed. Other device/precision changes require explicit recorded evaluation.
