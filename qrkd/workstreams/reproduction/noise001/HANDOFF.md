# NOISE-001 handoff

Native reproduction thread 01a20188-2cce-7e81-8618-62c82476ec7f. Execute in C:\Users\Ryaan\.codex\worktrees\qrkd-reproduction\qrkd at clean producer b76beb8466a69d8eeb7a2bdb46d15ad6db447025. Local interpreter from the earlier third-party source audit supplies Qiskit 1.4.5 and NumPy 2.2.6. All compute is synthetic and on one CPU. Existing registration and the actual compiler/routing/configuration are the inputs; no account credentials, provider API, calibration fetch or physics simulator service is needed.

```powershell
$proc = Get-Process -Id $PID
$proc.ProcessorAffinity = [IntPtr]4
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:QISKIT_PARALLEL = 'FALSE'
$env:PYTHONPATH = 'src'
$py = 'C:\Users\Ryaan\.codex\worktrees\qrkd-quantum-extensions\qrkd\workstreams\quantum_extensions\.venv\Scripts\python.exe'
& $py -B -X utf8 -m workstreams.reproduction.noise001.run artifacts/NOISE-001-fresh
& $py -B -X utf8 -m workstreams.reproduction.noise001.check artifacts/NOISE-001-fresh artifacts/NOISE-001-fresh/check.json
```

The replay verifier was committed at 4fdd0ae04a4ac56f87f8057af942c4fab405267f. Source JSON and five methods bind to the written original/revision or independently registered D1 variants. The retained raw directory is `artifacts/NOISE-001-N1-20261122`. Input SHA-256 dd252887ca04ba3f130ed2647b25bbc2652769b7803d9967f0c4ed47b6064504; run manifest 4206258f71ee0d5ac7e9c55cd197cebb69235301c3921ced379e23ed98f9a4ed; replay check b0732a6bc8e88f2d8235296c9617692c3558418f155a4c1c02113dc830939c8e. The manifest indexes all ten JSON tables and ten raw NPZ replicate files. The original physical shot allocation remains zero. A distinct reviewer should check the compiler topology and native-gate assumptions, parameter-shift/paired estimator, conservative error bound, cost conventions and prospective scope before accepting NOISE-001/F03.
