# W2-SMALL-R1-P8-GRAD fit-only native replay

The panel crosses two P8 seeds at three authenticated states with native fitting B4s 1, 43, 85 and 127. It retains each state's model, RNG, optimizer and GradScaler. The cold state is reconstructed and checked against the original paired state and independent initialization digest. Four original step-127 checkpoints are checked against archived pair seals and checkpoint digests and sizes. The source reads no development payload or scorer output. Original score-free arm receipts authenticate the terminal checkpoints.

For each of 24 cells, run the native ordinary and direct combined gradient from identical state. The combined route's first-window forward supplies its separately measured .025-weighted relation gradient through an additional loss-scaled autograd derivative. Native FP16 CUDA autocast, native GradScaler unscale and found-inf, and detached teacher remain intact. No live optimizer step is invoked. Nonfinite quantities are marked undefined and the actual would-skip decision remains in the receipt. The independently differentiated weighted term is distinguished from direct combined-minus-base and from a mathematically composed FP64 sum.

Native Torch AdamW applies two hypothetical updates only to independent detached copies of parameters, moments and step counters. Readout is the difference between the rounded FP32 successors and original parameters, with FP64 subtraction and reduction. Warm bias correction uses step 128 and cold uses step 1. Both preserve the original groups and decoupled decay. Actual found-inf produces zero counterfactual displacement. The original recipe has no clipping. The receipt retains all-parameter, per-module and per-block reductions, overflow, cancellation, wall times and peak memory. Model bytes and training optimizer state remain peer-local. The source rehashes all four checkpoints after its reads.

Use LF package bytes and the same remote project Python, source and files from P8.

    python -s -B -X utf8 run.py --mode gpu --base-root <clean-wt-eff-native-de70cf1> \
      --input-root <qrkd/artifacts/wiki4080-input> --utility-root <frozen-LU1-utility> \
      --efficiency-runner <pinned-EFF-benchmark.py> --exact-route <P8/exact_route.py> \
      --objective <historical-L2/objective.py> --route <historical-L2/route.py> \
      --amp-observer <MINILM-recovery/amp_observer.py> --fit-witness <P8/fit-witness.json> \
      --roster <P8/roster.json> --initialization <P8/initialization.json> \
      --registration <canonical-W2-SMALL-R1-P8-GRAD-registration.json> \
      --p8-root <qrkd/artifacts/W2-SMALL-R1-P8> \
      --output <fresh-qrkd/artifacts/W2-SMALL-R1-P8-GRAD> \
      --gate <signed-gate.json> --gate-sha256 <exact-digest> \
      --independent-review <signed-review.json> --owner-id 01a20287-35e1-74b0-afc2-4147f67919b6 --cpu-core 4

Use the same command in verify mode without the original output, diagnostic output, grant, reviewer and owner paths. It checks six pinned release members and excludes the validation data payload. The CPU test requires native-root, objective, exact-route, route and amp-observer as named paths. A genuine source review binds execution_id W2-SMALL-R1-P8-GRAD, decision accepted_p8_gradient_source and the exact run.py/probe.py source_sha256 mapping.

The future native owner must supervise one hard 180-second Windows Job including ingress, setup, hashes, probes and exit. The in-process guard reserves 12 seconds for evidence drain. Full work presents 6,522 paired owned positions, 13,044 physical route presentations, and 96 ordered auxiliary occurrences. Each cell uses two native B4 forward/backwards and one extra derivative from the combined first-window forward. The four original checkpoints total about 1.46 GB per complete hash pass. The new Job requires a separate source-bound grant after the confirmation and any triggered higher-priority Gaussian intervention vacate, with a recorded physical probe, device owner and independent review. The timeout is the maximum, not a measured cost.
