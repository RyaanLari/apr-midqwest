# Independent review of compiled noise and readout correction

A four-wire star fidelity circuit costs six CX gates on the complete graph and fifteen on a line under the registered basic router. Routing increased the six-pair student kernel RMSE under the stress channel from 0.05810 to 0.08741. For a Huber gradient on the prespecified pair, fresh finite calibration and 2,048 simulated shots per setting gave relative RMS errors of 0.356 and 0.566 respectively. The archived 64-draw values were 0.359 and 0.573. Each fresh estimate used 384 independent repetitions.

## Calculation

Reconstructed all five logical circuits and both layouts in Qiskit 1.4.5 at optimization level zero. The independent simulator propagates 256 Pauli expectation values. A local replacement channel multiplies the expectations that act nontrivially on its support by the gate survival probability. The matched classical control multiplies every nonidentity expectation by the survival probability of the whole native circuit. Independent bit flips attenuate each measured parity of weight w by (1−2e) to the power w. Inverting those attenuation factors gives the known-assignment reference. The same measured four-bit string supplies Z and neighboring ZZ, so the finite-shot calculation preserves their covariance.

All native depths, CX counts, and output wire maps matched. Across ten method/layout cells, four scenarios and two noise models, the largest forward discrepancy was 3.89e−16. Centered differences on all sixteen original input coordinates of the anchor pair matched reported raw and assignment-corrected gradients to 2.74e−11. All 20,480 archived replicate vectors were reduced again. Relative RMS gradient errors matched within 8.84e−10.

The independent shot sampler used a new seed, fresh joint multinomial draws and per-replicate estimated assignment from two independent 8,192-shot settings. It checked one projected circuit and both star routes at 256 and 2,048 shots, under local and matched classical perturbations. Across 24 raw/corrected comparisons, the largest gap between the fresh and retained mean squared gradient errors was 2.40 estimated Monte Carlo standard errors. Mitigation can amplify shot noise. For projected HS1ZZ on the line at 256 shots under stress, fresh relative RMS error rose from 0.828 to 0.971 after correction. At 2,048 shots it fell from 0.717 to 0.668.

The star schedule at 2,048 shots uses 135,168 cold data shots or 133,120 with a compatible frozen teacher. The projected schedule uses 430,080 or 417,792. Both add 16,384 calibration shots when estimating assignment. The model supposes perfect calibration-state preparation and independent symmetric bit flips. CPU compilation and simulation were measured. All device costs here count hypothetical shots and primitive applications. Physical executions were zero. Timing, price, site-dependent rates, coherent errors, drift, quantum advantage, and trained-student outcomes require separate evidence.

## Replay

Use the local Qiskit 1.4.5 environment with NumPy, one CPU thread and the retained canonical artifact root. Each program prints a machine-readable result. The first checks every payload bound by the run manifest.

```powershell
$noisePython = 'C:/Users/Ryaan/.codex/worktrees/qrkd-quantum-extensions/qrkd/workstreams/quantum_extensions/.venv/Scripts/python.exe'
& $noisePython -s -B -X utf8 workstreams/reviewer/noise001/verify.py C:/Users/Ryaan/Desktop/qrkd/artifacts
& $noisePython -s -B -X utf8 workstreams/reviewer/noise001/shots.py C:/Users/Ryaan/Desktop/qrkd/artifacts
```

The first launch under restricted filesystem access stalled during local numerical environment initialization and was stopped. The ordinary local replay completed twice, with no QPU or network access. Results are recorded in [results.json](results.json).
