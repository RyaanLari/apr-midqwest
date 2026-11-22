# Full-gradient check · Peer handoff

Use frozen protocol `65878cb0fb7f1b08a73788f23ed31eca87b19103` and runner `5cb317ec6c3bda78cf8d0124faf0804e3ee2ae28`, SHA-256 `57e3e4ddf0caf871ca9db4b14cf718ca580f2531392b0a67328e90270586c123`. Run once with CPU8 affinity, one Torch/BLAS thread, 900 s and 5.5 GiB outer limits, using the source worktree for the original native 104729 fit tensors. The CLI verifies its native source pins and the returned fixed PCA bytes. It reads only the WikiText-2 training payload. It records all-parameter and per-tensor gradient comparisons, checks tied weights, leaves the teacher frozen, performs no optimizer operations, and verifies post-run RNG and both models' state identities. [Protocol](PROTOCOL.md) · [Code](gradient.py)

```powershell
$py = '..\qrkd\.venv\Scripts\python.exe'
& $py -s -B -X utf8 $verifiedGradientRunner --repo . --inputs ..\qrkd\artifacts\wiki4080-input --cpu 8 --out handoff/language-minilm-v1/peer/w2-pca-r1-grad-v1/gradient.json
```

The first local synthetic smoke at `23b5a833b03589d95e79cdbb676c2d1b0154bf64` passed derivative and RNG/state checks, then encountered an unserializable NumPy boolean while writing the report. Its partial bytes are retained. The corrected runner converts summary scalars to Python floats and serializes fully before opening the output. The rerun exercised all 800 unique parameters of a tied-head synthetic student on three B4s. The first dense/analytic relative full-gradient difference was 4.36e−7, cosine 0.99999999999995 and maximum coordinate difference 1.49e−7. Both source models and RNG were unchanged. The artificial median ratio of 0.2043 exercised rejection of an oversized λ=4 auxiliary gradient. No real model was loaded locally. [Complete smoke](smoke-v2.json) · [Retained first attempt](first-smoke-partial.txt)
