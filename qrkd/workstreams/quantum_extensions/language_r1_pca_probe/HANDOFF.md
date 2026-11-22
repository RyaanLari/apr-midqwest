# W2-PCA-R1-PROBE execution handoff

The protocol was frozen at `3ee695c6b75d35c6fa087d17a176a62b5987017e`. The portable runner is `cd8427de091ea3b972acc259c66b553931ccf1d0` with SHA-256 `4dc4d93ab7583c5b4e6160b5e40ff717bb916daa859941de2f54d9bb3afb14e1`. It uses NumPy, CPU PyTorch, psutil and the existing Git objects. Source data stay in the peer's existing six NPZ archives. The run emits only a small JSON result and a reusable two-role basis/mean archive. No model, corpus, optimizer or development input is needed. [Protocol](PROTOCOL.md) · [Runner](probe.py)

Run from the peer's `wt-fit-alternative` root. Set `$probe` to the verified runner delivered by the coordinator's liaison. Use an unused output directory. The physical archive directory is the one listed in the original ALT peer return. Apply the assigned ten-minute wall cap. Return both output files and their SHA-256 digests, with CPU and invocation scope.

```powershell
$py = '..\qrkd\.venv\Scripts\python.exe'
$raw = 'handoff/language-minilm-v1/peer/fit-only-alternative'
$out = 'handoff/language-minilm-v1/peer/w2-pca-r1-probe-v1'
& $py -s -B -X utf8 $probe --repo . --archives $raw --out $out --cpu 8
```

The fitting rosters have 256, 237 and 256 owned predictor rows on batches 10, 52 and 94, giving 749 distinct (article, offset) keys. The three held rosters each have 256 owned positions. Their articles and owned predictor keys have zero overlap with those used in the PCA fit. The primary fixed graph therefore retains its four ordered occurrences in each of held batches 34, 73 and 115. These statements are from frozen training metadata before any PCA measurement.

### Engineering check

The synthetic fixture used distinct teacher and student widths, partial overlap by construction, a live signed student gradient, a detached teacher and a complete open-chain statevector calculation. It excluded three duplicated fit/held predictor occurrences, two affected graph vertices and three affected edges while preserving the remaining edge. Maximum analytic/dense score or gradient discrepancy across both methods and all retained synthetic pairs was 7.78e−16. The artificial data failed the energy and teacher-tail gates. This exercises the negative decision path. Receiver time was 1.77 seconds on one CPU thread. [Synthetic result](smoke-v1/geometry.json)

```powershell
& $py -s -B -X utf8 $probe --smoke --cpu 1 --out smoke-fresh
```

Raw training effects and coverage outcomes were outside this probe. Only a passing complete production geometry gate would justify asking for the separate same-state full-parameter gradient check fixed in the protocol.
