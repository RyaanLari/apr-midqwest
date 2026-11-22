# Eight-pair small-effect WikiText-2 pilot

The eight pilot seeds come from the sealed roster. Each seed trains one cold ordinary KD model and one cold row-L2 sparse R1 model in the roster's counterbalanced order. Both builds use the same seed-specific initialization and native stochastic stream. The teacher, 127 B4s from donor 209837, 32,976 training targets, optimizer, full-vocabulary CE/KD, and 118,080 released targets are shared across all 16 arms. The R1 actor is the byte-identical prior RTX 4070 row-L2 actor at λ=.025. It uses the original sparse first-window pair graph, including repeated edges, with 507 relation occurrences over one complete dose. The independent ordinary implementation calls native train_update directly.

Run from a portable source bundle with LF source bytes. The dependency paths below identify existing immutable transport files. The seven-file M1 inputs, teacher checkpoint, validation projection, custody receipts and shared native source stay in place.

    python -s -B -X utf8 run_pilot.py --mode gpu --base-root <clean-de70cf1> \
      --input-root <wiki4080-input> --utility-root <W2-LU1-utility-helpers> \
      --minilm-root <W2-MINILM1-immutable-helpers> --gmatch-root <GMATCH-immutable-helpers> \
      --efficiency-runner <EFF-LM-01/benchmark.py> --validation-projection <wikitext2-full-dev.jsonl> \
      --prior-utility-dir <actual-sealed-W2-LU1-output> --amp-observer <MINILM-recovery/amp_observer.py> \
      --fit-witness <LU1/training-witness.json> --registration <canonical-P8-registration.json> \
      --pre-pilot <reviewer-PRE_PILOT.json> --roster <tensor-roster.json> \
      --exact-route <classical/exact_route.py> --objective <old-W2-L2-R1/objective.py> \
      --route <old-W2-L2-R1/route.py> --output <fresh-peer-artifacts/W2-SMALL-R1-P8> \
      --gate <signed-pilot-grant.json> --gate-sha256 <raw-sha256> \
      --independent-review <signed-source-review.json> --owner-id 01a20287-35e1-74b0-afc2-4147f67919b6 --cpu-core 4

Use the peer's supervised Windows Job Object for the whole invocation, with an independent monotonic hard timeout of 1,200 seconds including process ingress, native setup, sixteen arms, scoring and exit. Retain the outer process start/stop, PID, observed device identity, elapsed wall, timeout/exit disposition and stdout/stderr. The native budget precharges each physical attempt, each article ownership and a 30-second internal drain reserve. It records exact Adam and GradScaler evidence and restores dropout RNG after a verified skip before repeating the same cursor. A fourth skipped update stops the arm before any further precharge. A partial remains in its original fresh output and cannot be relaunched under this one-invocation grant.

Use the same command with --mode verify and omit gate, review, owner ID, output and prior utility output to verify source and released input byte identity without initializing Torch or CUDA. The utility layout separates the original SPEC-002 data source from the corrected training ledger within the input root. A pure design description is available with --mode describe. Run the CPU structural tests with python -s -B -X utf8 test_pilot.py.

Large optimizer/model checkpoints stay in escrow on the peer. At fifteen to sixteen completed arms this is roughly 5.8 GB total plus one atomic temporary file. Fit attempts, native logs, per-article sufficient statistics and per-arm endpoints are also peer-local under escrow/seed-N/ARM. Public status/events contain count, resource and protocol identities plus opaque seals. The independently authorized variance custodian can read escrow locally and returns only the prespecified blinded variance, integrity and charge receipt before the confirmation size or unfeasibility is signed. Protected articles remain outside the job.
