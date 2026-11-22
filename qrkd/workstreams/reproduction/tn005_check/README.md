# TN-005 independent check of kernel and gradient accuracy

On 2026-11-22 UTC the frozen TN-005 backend reproduced a two-qubit example in which normalized rank-one truncation gives the exact kernel at an input point and halves its derivative. The feature parameter t appears in both rotation blocks of S02. The rank-one and structurally exact paths gave k=0.12500000000000003 and 0.12500000000000006, respectively. The gradients with respect to t were 0.1875000000000001 and 0.3750000000000001. The local discarded probability reported at the anchor summed to 5.48×10⁻³³ in float64 and is exactly zero analytically. Both internal Schmidt gaps equal one analytically. The backend’s returned gradient matched central finite differences of its own truncated scalar for all four coordinates to 3.15×10⁻¹¹. The corresponding maximum error on the exact route was 4.65×10⁻¹¹. [Analytic derivation](AMENDMENT.md) · [Backend measurements](measurements/backend.json)

For a frozen zero teacher kernel, single-pair Huber loss and scalar SGD rate 0.1, the first exact step in t was −0.0046875. Rank one gave −0.00234375. At this anchor the kernel value and Huber loss agree exactly while one training coordinate takes half the step. This is a scalar diagnostic at one point. The parameter can affect a student feature, but training trajectories, downstream performance, typical error frequency and any allowed approximation tolerance require separate measurements. [Dense finite differences and optimizer arithmetic](measurements/two_block.json)

Two further controls isolate the cause. In the one-block state with its final entangler retained, rank one at t=10⁻⁶ had kernel error 2.50×10⁻⁷ and derivative error 0.25 with discarded probability 2.50×10⁻¹³. At t=0 the state and scalar agree exactly and the same derivative error persists. For the distinct Schmidt tie at t=π/2 the left and right limits of the truncated |00⟩ fidelity are 1 and 0. At offset 10⁻⁶, crossing the jump gave a symmetric quotient of −500,000 while the two smooth-branch derivatives were zero. The exact derivative at the tie is −1/2. The backend rejected the gradient at the same tie for its active first-wire Hilbert–Schmidt measurement, which on this example has the same scalar. A product-state control with a varying target angle yielded the correct nonzero derivative −√3/4 at full and restricted bond. The backend’s one-block fidelity kernel removes the common final entangler and therefore avoids the first one-block example. Its two-block implementation retains the internal cut used by the main witness. [One-block derivation](PROTOCOL.md) · [Measurements](measurements/check.json)

## Reproduction

The one-block proof and runner were frozen in `adeecbf10816f6993c6a53a3a3a9d03f27c2fffa`. The two-block amendment and comparison were frozen in `051d3dd63629e7b22bdb1fef7a05192ba2b66a13` before execution. The independent scripts use dense matrices and a full NumPy SVD. The comparison also loads the reviewed local Git blob `a14115a6c8ef1096911c063f973859594a44a1e6:src/qrkd/truncated_mps.py` and requires that its dense/MPS dependencies match the producing commit. This comparison ran in the reproduction tree with clean tracked content, one CPU thread bound to Windows logical CPU 2, NumPy 1.26.4, PyTorch 2.7.1+cu118 on CPU, and no training datasets.

Run the following commands with a fresh output directory from the repository root, with the frozen backend commit available in the Git object database. Each script refuses to overwrite its output.

```powershell
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]4
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = 'src'
$raw = 'artifacts/tn005-independent-replay'
New-Item -ItemType Directory $raw | Out-Null
foreach ($check in 'check','two_block','backend') {
    & C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -X utf8 "workstreams/reproduction/tn005_check/$check.py" "$raw/$check.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```

Raw store `artifacts/tn005-independent-20261122/`. The tracked measurements contain identical Git blob bytes. SHA-256 and file sizes follow.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| check.json | 5,199 | 4dc5530b90aa1354ed28fa7d9013ba6021e012ff2087db728aa4a40656361b8e |
| two_block.json | 793 | fb3612ae0cd0f6bb61fcb14774abf25f616ed40aa28237fbd18a5ddee5fe016d |
| backend.json | 5,669 | 1310044bd40aa4e420609c62586ff26f6cc3ee75772284f56add5d2f87acdbad |

Handoff to TN-005 producer and native reviewer. The backend comparison supports the claimed first-order VJP on these smooth inputs and explicit tie rejection on the tested projected input. It also exhibits a regime in which its accurate derivative of the approximate calculation differs materially from the exact training objective. D02 remains open for distributional and trajectory checks. No jobs remain active.
