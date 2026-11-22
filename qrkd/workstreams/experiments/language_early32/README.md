# W2-EARLY32 native runner

This separate exploratory cohort studies the original cold ordinary KD and the same row-L2 sparse R1 treatment after the first 32 successful updates of the existing 127-update tape. The six fresh seed pairs have three ordinary-first and three relation-first positions. Every arm keeps the original teacher, T=2, beta=.5, native CE/KD, weight .025 for the treatment, original first-window relation pairs including the duplicate, dropout seed, concrete initialization, FP16 AMP, AdamW and public development ownership.

The signed P8/C fitter body is reused verbatim except for the endpoint and article path strings. The dose, original tape-prefix hash, expected target and edge counts, and finite physical cap come from early_contract.py. Its observe_route is imported directly from the original verified fit.py, including native overflow telemetry and no-silent-retry behavior. Each arm first verifies exactly 32 real optimizer applications, 8,365 scientific fitting target presentations and 128 ordered auxiliary occurrences for the treatment. The original article evaluator then writes the single endpoint-0032.json plus 28 dev-step-0032/article-NN.json files. Those sidecars contain the original binary64 flat article NLL sums and exact owner-key digests. A same-article nested sum may differ by one representable binary64 value. Use the flat total.

Reuse the original released files on the same private workstation checkout.

    python -s -B -X utf8 run.py --mode gpu --original-runner-dir <signed-C-R2-original-four-files> \
      --base-root <clean-de70cf1> --input-root <wiki4080-input> \
      --utility-root <P8-shared-utility> --minilm-root <P8-shared-minilm> --gmatch-root <P8-shared-gmatch> \
      --efficiency-runner <existing-EFF-benchmark.py> --validation-projection <original-full-public-dev.jsonl> \
      --prior-utility-dir <old-LU1-native-receipts> --amp-observer <original-amp_observer.py> \
      --fit-witness <original-127-step-training-witness.json> --registration <P8-original-REGISTRATION.json> \
      --pre-pilot <P8-original-PRE_PILOT.json> --roster <P8-original-roster.json> \
      --early-registration <E32-canonical-registration.json> --early-roster <E32-frozen-six-seed-roster.json> \
      --exact-route <original-exact_route.py> --objective <original-row-L2-objective.py> --route <original-route.py> \
      --output <fresh-peer/W2-EARLY32> --gate <separate-signed-early32-gate.json> --gate-sha256 <its-raw-digest> \
      --independent-review <early32-actor-review.json> --owner-id 01a20287-35e1-74b0-afc2-4147f67919b6 --cpu-core 4

The positive source review JSON has execution_id W2-EARLY32, decision accepted_early32_source, exact source_sha256 for run.py, early_contract.py and fit32.py, early_roster_sha256, and early_registration_sha256. The corresponding gate template includes exact protocol/tape/actor bindings. Fill the actual fresh output path hash and independent approved review digest. The external Windows Job must bind the complete command and positive grant, include ingress and exit, and enforce 600 seconds inclusive on the same RTX 4070 Laptop with an independently pinned nonsibling controller. The native meter leaves a 30-second evidence-drain reserve and treats any interrupted or incomplete cohort as censored. It charges verified AMP repeats separately, can never precharge more than 35 attempts per arm or 420 across 12 arms, and accepts at most 384 distinct optimizer applications and 1,416,960 score-target presents. Probes and all scientific bytes remain in escrow until complete independent status. No automatic relaunch.

For CPU-only verification use --mode verify without the prior-utility-dir, output, new gate, gate hash, reviewer or owner arguments. It checks published original bytes and both preregistrations without Torch/CUDA. To exercise the cap, exact fitter transformation and actual planned seed/tape metadata, run python -s -B -X utf8 test_early32.py from this worktree. The prespecified run description is available via --mode describe.

The observed W2-L2-R1 synchronized native update time was 42.960 s for 127 steps and its one article-panel score took 5.387 s. These imply about 130 s across the 384 early applications and 65 s across the twelve native scorers, before host setup, checkpointing, receipts, thermals and pressure. The earlier complete eight-pair Job took 938.468 s and the 22-arm confirmation took 1753.952 s across two Jobs, inclusive. A reasonable early panel forecast is 280–430 outer seconds on the same machine. The hard cap stays 600 seconds. Twelve full optimizer checkpoints total roughly 4.37 GB peer-local, plus a temporary and receipt margin. This runner requires 5.6 GB free and does not transfer fitted states or duplicate original raw data.
