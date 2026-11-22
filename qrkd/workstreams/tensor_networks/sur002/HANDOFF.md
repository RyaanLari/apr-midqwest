# Replaying SUR-002 T1

The prospective registration is 04d1ed2, frozen membership is 4f80e6e, and training implementation is 11ba87d2b3f054f46c5c222dc9ea20663286b9c0. Use the local project Torch environment and an empty raw output. The analysis uses SciPy, NumPy and Matplotlib from Anaconda. The default process is CPU-only with one library thread and affinity to logical CPU 6. The source selection reads published training images plus identity-only grouping ledgers. The new development cohort was excluded from the SUR-001/BANK cohorts and P1 selected development pool. Prior REP use of published-training data and the pre-existing common teacher are part of its provenance.

```powershell
$py = 'C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe'
$ana = 'C:/ProgramData/Anaconda3/python.exe'
$canon = 'C:/Users/Ryaan/Desktop/qrkd'
$raw = 'artifacts/SUR-002-T1-independent-replay'
$derived = 'artifacts/SUR-002-T1-independent-derived'
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -s -B -X utf8 -m unittest discover -s tests -p test_surrogate_trial.py -v
& $ana -s -B -X utf8 workstreams/tensor_networks/sur002/cohorts.py $canon 'artifacts/SUR-002-recomputed-cohort.json'
& $py -s -B -X utf8 scripts/run_surrogate_trials.py train --canonical $canon --raw $raw
& $py -s -B -X utf8 scripts/run_surrogate_trials.py seal --canonical $canon --raw $raw
```

The score-free cohort file must have SHA-256 3059c9f72dd2848a046def505504b8c9066dbf95a97461d015312a7ac3abd1d4. The seal stage writes a digest for each trained state, learning history, refresh state and the complete fit-source setup. In a separate replay worktree, commit the new `workstreams/tensor_networks/sur002/training_seal.json` before running the score stage. Each independent run contains new wall timings and therefore has its own seal. The original custody record remains tied to its original raw files.

```powershell
& $py -s -B -X utf8 scripts/run_surrogate_trials.py score --canonical $canon --raw $raw
& $py -s -B -X utf8 workstreams/tensor_networks/sur002/terminal_diagnostic.py $canon $raw
& $py -s -B -X utf8 workstreams/tensor_networks/sur002/replay_panels.py $canon $raw
& $py -s -B -X utf8 workstreams/tensor_networks/sur002/projection.py $canon $raw "$raw/panels/projection.json"
& $ana -s -B -X utf8 workstreams/tensor_networks/sur002/analyze.py $raw $derived --canonical $canon
& $ana -s -B -X utf8 workstreams/tensor_networks/sur002/sensitivity.py reduce $canon "$derived/quality_sensitivity_results.json" --raw $raw
& $ana -s -B -X utf8 workstreams/tensor_networks/sur002/plot.py $derived
```

A bounded verification can recompute the six first-seed trajectory panels from retained primary receipts using `replay_panels.py` in a copied raw store with its `panels` subdirectory initially absent. The verifier compares all 768 objective values, all 30 scheduled model fingerprints, and the recomputed fit parameters at each live Nyström update. The public SUR-001 independent dense matrix reference checks exact raw-coordinate gradients on the retained sensor views.

The per-seed receipts retain the true fp32 initialization and final student hashes, all 128 actual objective values, complete ordered tapes, first Adam update discrepancies, and per-step training costs. Each actual online fit records the historical inputs, feature creation, support rank, original state encodings, Gram queries, spectrum and serialized new parameters. The STRUCT runs' diagnostic shadow refits have training_cost=false and do not affect optimization. Train-sourced diagnostic raw matrices and paired gradients carry no final development labels. The quality file retains all 1536 predictions per view and model along with CE numerators and integer correct counts.

The primary evaluation uses all 1,536 registered images. Before quality evaluation, an audit found that four primary images had appeared in the fit portion and one in the development portion of the earlier 320-image TRAIN-001 source model run feeding BANK-001. The prespecified component-exclusion sensitivity keeps 1,531 images. The preceding campaign-wide REP exposure applies to both denominators.
