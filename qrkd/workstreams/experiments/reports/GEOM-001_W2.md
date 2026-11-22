# GEOM-001 W2 — Fit-only geometry and causal trial readiness

November 22, 2026 UTC. The six-layer, width-384 native WikiText-2 student passed 96 fit-only geometry cells against the pinned public GPT-2 teacher. The 24-slot C01 readiness check found 11 terminal receipts and opened zero outcome files. The winning base slot and the causal development results therefore remain pending. [Frozen geometry and selection rules](../../../research/protocols/GEOM-001-W2-V1.md) · [Machine-readable evidence](../../../research/evidence/GEOM-001-W2-V1.json)

## Fit-only gradient evidence

Two genuine, same-recipe B4×128 optimizer updates used four fit windows and 319 exact owned targets each. The corrected article manifest and train payload hashes, tokenizer, source groups and native paired schedule digests were verified before the model forwards. Inputs came from the released fit lane. Both native CE+KD optimizer updates changed the actual student tensors; the weighted objective arithmetic agreed with the independently reconstructed owned-token mean within 9.42e-8. The teacher tensor fingerprint stayed fixed and its parameters received no gradients. [Fit gate](../../../artifacts/geom001-w2-fit-v1/fit-gate.json)

The base geometry matched the accepted native auxiliary loss and all eight embedding, block and LayerNorm parameter-gradient witnesses exactly for both seeds and all six scale/weight slots. Every reachable block had a live relation gradient in the factor replacements. The penultimate tap had an exact absent direct path to the sixth block, where the unchanged CE/KD path remained live. The eight ordered tuple intervention retained the native four occurrences as its prefix, including the repeat. A finite short-row fixture also covered empty, singleton and repeated pairs. [Seed 104729](../../../artifacts/geom001-w2-fit-v1/fit-seed-104729.json) · [Seed 104759](../../../artifacts/geom001-w2-fit-v1/fit-seed-104759.json)

The first registered slot is shown below for scale 1 and λ=.025. The ratio divides the L2 norm of the weighted relation gradient by the L2 norm of same-start CE/KD on the measured parameter tensors. The fit gradients characterize scale and liveness for these initial tapes. A larger derivative alone leaves the eventual causal development contrast unresolved.

| Geometry | Ratio, seed 104729 | Ratio, seed 104759 | Primary C04 factor |
| --- | ---: | ---: | --- |
| Native final tap | 0.000232 | 0.000185 | Reference |
| Penultimate tap, same LayerNorm | 0.000206 | 0.000351 | Yes |
| 16 equal bins | 1.3e-05 | 4.25e-05 | Yes |
| Row L2 | 0.0398 | 0.0687 | Yes |
| Eight tuples | 0.000247 | 0.000733 | Yes |
| Outer λ .1 | 0.000928 | 0.000742 | Yes |
| Amplitude ×2 | 0.00332 | 0.00253 | Descriptive |
| Teacher endpoint cycle | 7.59e-05 | 0.00136 | Descriptive |


The pre-score source amendment preserves the original C01 rank. The fit gate determines whether geometry can proceed at that winner. A fit failure would leave the winning C01 slot unchanged and mark the geometry study unavailable. All six passed the fit gate here. The resolver still requires all 24 terminal fixed-dose C01 records and the exact paired source and checkpoint identities. [Blinded readiness record](../../../artifacts/geom001-w2-readiness-v1/selection-pending.json)

## Measured execution and continuation

PID 1340 exited 0 on one logical CPU. Total wall was 460.264 s and CPU time 161.344 s. Windows peak working set was 1,766,277,120 bytes. The two full-vocabulary B4 optimizer steps took 55.923 and 70.996 wall seconds, or 23.078 and 25.891 process CPU seconds. Extrapolating the observed single-step wall times to 127 updates yields 118.37 and 150.27 minutes per CPU fit before development evaluation. This is a shared-host projection from two updates. The first completed C01 GPU fits measured about 6–10 minutes per full fit including development. Eighteen such geometry fits, including diagnostics, would take roughly 1.8–3 hours under that range. The selected-slot calibration uses the eventual winner, exact source device and six fit-only updates across the base, earlier tap and tuple-count cases. A selected-slot GPU timing receipt and two-seed causal endpoints remain outstanding. [Fit manifest](../../../artifacts/geom001-w2-fit-v1/manifest.json) · [C01 measured interleave](../rep001/CUSTODY.md)

The active REP/C01 rotation and confirmation lanes stayed unchanged. Both checked process invocations and sha256 fingerprints are in the evidence index. Replay into fresh output names. The existing pinned BASE snapshot is a read-only code dependency.

~~~powershell
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/experiments/geom_language/run.py --mode probe --base-root artifacts/base002-language-cuda-source-de70cf1 --model C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-gpt2-checkpoint-20261122T050508Z/model --language C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-language-sources-20261122T045645Z --ledger-dir C:/Users/Ryaan/Desktop/qrkd/artifacts/proto001-wikitext-articles-v2 --output artifacts/geom001-w2-fit-v1-replay --wall-minutes 8
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/experiments/geom_language/run.py --mode resolve --base-root artifacts/base002-language-cuda-source-de70cf1 --study artifacts/rep001-base002-v2-interleave-02/language-c01 --fit-probe artifacts/geom001-w2-fit-v1-replay --output artifacts/geom001-w2-readiness-v1-replay --wall-minutes 3
~~~
