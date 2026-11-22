# W2-MINILM1 CPU objective and gradient calibration

The prospective MiniLMv2-style control was frozen before accessing any W2-LU1 scores. Its live GPT-2 causal objective and four-anchor full-parameter calibration both passed on CPU. The diagnostic coefficient was **0.1002479375** and the matched root-sum-square relation-gradient norm was **1.4737591043**. An independent CPU implementation obtained 0.1002479413. A future paired run uses its own matched target-device calibration and the existing registered schedule. [Prospective protocol](PROTOCOL.md) · [Source and receipt hashes](evidence.json)

The fixture captured native final-block GPT-2 fused Q/K/V from the first physical fit window. QQ, KK and VV each split into 12 contiguous relation heads and use roles' head widths 32 and 64 for scaled dots. The ordered later-query occurrences are [1,2,1,3], with 2,3,2,4 valid causal keys including self. Exact same-window role identities and right-pad/owned masks are verified before forming a row KL. The raw objective averages over all three projections, heads and query occurrences. [MiniLMv2 primary source, Eqs. 5–8](https://aclanthology.org/2021.findings-acl.188.pdf)

| Fit B4 | Owned targets | R1 gradient L2 at coefficient 4 | Raw MiniLM gradient L2 | Gradient cosine |
| --- | ---: | ---: | ---: | ---: |
| 1 | 319 | 0.51272619 | 7.93449963 | 0.133878 |
| 2 | 256 | 1.22161662 | 7.07947812 | 0.102443 |
| 3 | 256 | 0.19339302 | 7.40412166 | 0.026809 |
| 4 | 256 | 0.61589750 | 6.94458393 | 0.085037 |

The first four structurally valid logical batches are 1–4 of the seed-209837 tape. The raw MiniLM norm across them was 14.7011414005. The weight matches four-batch root-sum-square magnitude. Individual stochastic batches and vector directions still differ. The MiniLM path reaches the tied token embedding and all earlier blocks. It leaves ten auxiliary gradients absent downstream of the last-block QKV tap, including its output projection, final block MLP and final layer norm. Those parameters retain the unchanged CE/KD paths in the portable training runner. The full norm accounts for absent auxiliary terms as zeros and counts the tied embedding/head once.

On the synthetic oracle, the objective value agreed within 3.5×10⁻¹⁸ and the entire student projection gradient within 8.7×10⁻¹⁹ in float64. Perturbing future positions left the targeted earlier query unchanged, and gradients on excluded positions were zero. Removing the duplicate changed the loss from 0.01139030 to 0.01149328. The two-anchor case retained two valid keys and repeated query occurrences. Four malformed or degenerate supports failed explicitly. Actual fit-window objective differences from independent row calculations were below 9×10⁻⁸ in FP32. The native teacher remained fixed and detached. The verified initialized student tensor hash was unchanged across all four diagnostics.

The first synthetic attempt used bitwise equality for a two-occurrence reduction of equal values. The corrected fixture uses a 10⁻¹² FP64 absolute tolerance for that mathematical equality. The loss implementation and prospective settings stayed fixed. Runtime was 31.37 s on one Torch thread and CPU2, with zero optimizer updates, development scores, protected data, or GPU work.

## Replay and handoff

The optional live source is objective.py from e064532. The full CPU fixture was executed from a8ba64e. The portable runner should capture the fused projection from the same native first-row forward and release the hook after that forward. The raw loss has no coefficient internally. Use the immutable first four eligible B4s and the same target device/precision across reference and candidate terms for live calibration. Preserve the native task/KD weighting, standard evaluator and registered dose. This packet adds no training outcome.

~~~powershell
$py = 'C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe'
$ledger = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\proto001-wikitext-articles-v2'
$model = 'C:\Users\Ryaan\Desktop\qrkd\artifacts\spec002-gpt2-checkpoint-20261122T050508Z\model'
& $py -s -B -X utf8 workstreams/classical_baselines/language_minilm/fixture.py $ledger $model artifacts/w2-minilm1-cpu-fit-replay
~~~
