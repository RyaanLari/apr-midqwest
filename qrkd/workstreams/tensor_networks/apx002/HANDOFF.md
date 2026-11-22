# APX-002 replay

The raw destination should be a fresh directory. The original two domain processes ran sequentially on logical CPU 6, sharing their host with other campaigns. Use the producer source commit for the training commands and keep the analysis scripts from the evidence commit for reduction. The comparative tape dependency is materialized from immutable Git objects into the output. This requires the BASE-002 source object b46a14ca59488d0dfb6017f636fe8ac3f4666dfb in the local object store. No checkout from the classical role is needed to run the primary trials.

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
$analysis = 'C:/ProgramData/Anaconda3/python.exe'
$canon = 'C:/Users/Ryaan/Desktop/qrkd'
$raw = 'artifacts/apx002-p1-replay'
$report = 'artifacts/apx002-p1-replay-reduction'
$env:PYTHONPATH = 'src'
& $py -s -B -X utf8 -m unittest discover -s tests -p test_approximated_training.py -v
& $py -s -B -X utf8 scripts/run_approximation_trials.py --domain vision --canonical $canon --output $raw
& $py -s -B -X utf8 scripts/run_approximation_trials.py --domain language --canonical $canon --output $raw
& $analysis -s -B -X utf8 workstreams/tensor_networks/apx002/summarize.py --raw $raw --out $report
& $analysis -s -B -X utf8 workstreams/tensor_networks/apx002/plot.py "$report/summary.json" "$report/paired_quality.png"
& $py -s -B -X utf8 workstreams/tensor_networks/apx002/zero_error_witness.py
```

For a bounded independent replay add `--seed 104729` to the desired training command. Compare the initial state and paired tape hash, final integer digit counts or pooled NLL, and first-step comparands; recorded wall times vary on the shared host. A single-seed replay is intentionally insufficient for the full-summary reducer.

The ordinary-KD comparison uses two already completed independent C01 receipts and checkpoints. Point `--base-raw` at the retained BASE-002 trial directory and run `matched_kd.py --base-raw <directory> --raw <primary-raw> --output <output.json>`. It verifies identical teacher, initial tensors, schedule, evaluation IDs, output-KD objective, and 128 updates for seeds 104729 and 104759.

Stored training coordinates are designated fit/development only. For MNIST all 8,192 eligible fit rows enter the shared teacher training, while each individual 128-update student sees 2,048 sampled physical examples in its first epoch. The evaluation cohort has 2,048 disjoint physical examples. Language uses 16 of 24 eligible fit documents per seed and all 24 disjoint development prefixes. No official test access is necessary.
