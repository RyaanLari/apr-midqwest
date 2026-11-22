# Teacher predictive geometry · source and model-free preflight

The study uses six fixed training windows, 24 cached final-layer teacher vectors and the teacher's own full-vocabulary predictions at those exact causal positions. The primary alignment statistic uses the six unique edges in each window. The native repeated 01 occurrence remains weighted in a separate report. Both analyses relabel entire endpoints inside each window, preserving the edges that share vertices. [Frozen design](PROTOCOL.md)

No historical full-vocabulary logits covering these six exact windows were found in the authenticated archives. Their numerical arrays contain teacher and student hidden states and derivatives. The compact cache contains 24 FP32 teacher vectors whose per-row hashes bind them to their enrolled predictor keys and the native tape. The staged CPU command applies the published model's tied bias-free vocabulary head to these rows. It hashes the exact public archive and loads the head tensor in isolation. It requires six head calls and no transformer pass. The only matrix has about 154.4 MB of FP32 data and the 24 raw output vectors have about 4.82 MB. The eventual wall time includes the checkpoint hash scan, imports, head mapping and vocabulary projection. [Archived input and dense parity](local-cache/cache-verification.json)

The first frozen window matched explicit one-layer Ry and ascending adjacent CNOT dense states to 5.55e−16 for native R1 and 4.44e−16 for row-L2 R1. Historical FP32 arithmetic matched the FP64 form to 5.47e−8 and 1.85e−7, respectively. The synthetic probability check recovered an analytic Bernoulli divergence, the upper bound of log 2 for nearly disjoint output distributions and zero for identical outputs. A disposable GPT-2 confirmed that a selected final hidden row projects through the tied bias-free head to the same logit vector as the normal model route. The exact product null over 24⁶ relabelings was checked against brute-force small products and known full-size tails. One initial synthetic fixture expected a second extreme tail under reversed edge ranks. That reversal exchanges a triangle and a star and is unavailable under a whole-vertex permutation. The corrected expectation passed with the frozen statistic unchanged. [Synthetic checks](smoke.json)

## Replay

Run the model-free checks with an existing project interpreter and new output paths.

~~~powershell
python -s -B -X utf8 workstreams/classical_baselines/language_predictive_geometry/smoke.py --output <fresh-smoke.json>
python -s -B -X utf8 workstreams/classical_baselines/language_predictive_geometry/probe.py --repo <retained-checkout> --cpu <assigned-core> --cache-only --output <fresh-cache-result>
~~~

The field packet stages only geometry.py and probe.py from f268cf6a591fe1e5d9d39b5599958174b0f5d333. Count one numerical CPU thread. The retained checkout supplies the immutable history and data references. A fresh output outside model inputs is required.

~~~powershell
python -s -B -X utf8 <packet>/probe.py --repo <retained-checkout> --model <wiki4080-input>/spec002-gpt2-checkpoint-20261122T050508Z/model --cpu <assigned-peer-core> --output <fresh-result>
~~~

No actual teacher weights, model logits, next-token labels or quality scores were opened in the local preflight. The real teacher comparison is separately scheduled with peer checkpoint custody. Completion requires the compact distance/statistics return and measured execution time. The raw logits can remain with the peer under their SHA-256. [Staged source identities](packet.json)


The authorized CPU8 field return is sealed and reconciled. [Results, custody and exact-null replay](FIELD.md)
