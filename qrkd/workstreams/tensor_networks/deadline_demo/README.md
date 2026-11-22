# One WikiText pair, two ways to compute its fidelity

From the repository root in Windows PowerShell, run:

```powershell
.\.venv\Scripts\python.exe -B .\workstreams\tensor_networks\deadline_demo\demo.py
```

The local Python environment needs PyTorch. The command took 9.63 seconds on the rehearsal CPU including import, with reference PyTorch 2.7.1. All tensors stay on one CPU thread. The 9,216-byte fixture contains just two aligned token positions from one WikiText-2 fitting window, including the original 384 student coordinates and 768 teacher coordinates at each position. It requires no network, model weights or training. For an immediate browser demonstration, open the embedded [HTML](BROWSER-FALLBACK.html). The unedited [console transcript](TRANSCRIPT.txt) gives the fallback numbers.

**What to show.** On the real student pair, the dense statevector gives 0.32723067478525564 and the classical formula gives 0.32723067478525569. Across all 768 raw student input coordinates, the largest absolute derivative difference is **6.94 × 10⁻¹⁸**, within the frozen 10⁻¹¹ threshold. The derivative norm is 0.288402412; moving the two raw rows along that direction gives the same measured slope to nine displayed decimals. The final line also checks that the ordinary signed student derivative reaches the raw rows while the row-L2 teacher target is detached. The two teacher scores agree to 2.22 × 10⁻¹⁶. The Huber calculation shows one genuine edge's contribution at λ=.025 before averaging with the other native edges.

**Why the two computations agree.** Each token's hidden vector is averaged into 32 consecutive bins. After Euclidean row normalization, bins 0, 4, …, 28 sum into the first wire's angle, and analogously for the other three. The dense path prepares four Ry rotations and applies the same ordered CNOT staircase to both tokens. A common unitary preserves their inner product. Squaring the overlap therefore gives the product of four factors, each `cos²((θ_left − θ_right)/2)`. The demo differentiates the dense state using PyTorch and independently computes the product's analytical derivative through bin averaging and row normalization. This verifies the one-block global fidelity and its local derivatives on this pair. A training benefit is a separate empirical question.

**Source.** Original enrollment was fitting batch 10, first physical window [1280, 1408) of wikitext2:train:row31458, token IDs 743 and 284. Local predictor positions 63 and 84 are absolute article offsets 1343 and 1364. The local raw rows are byte-for-byte selections from the original FP32 model export, evaluated here in FP64. The compact fixture SHA256 is `3ddb61839e101dfbff1b7d1d11a37f650d790f0b78ca66a0feb8120dc48b0921`. The user's standalone browser file is included byte-for-byte, SHA256 `f90d4c5a86c6d1699293ecb98aa8948f99f4b37355a9236a2dfdbb5eb9354ce9`. Browser and CPU reductions can differ in their final binary64 digits. [Feature and source hashes](fixture.json)
