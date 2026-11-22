# SHOT-002 T1 — Finite-shot student training on paired development tapes

November 22, 2026 UTC. F02. The experiment completed 148 paired-development fits and 14,624 real optimizer updates on one CPU. It used independent Pauli-count samples to estimate the first-wire Hilbert–Schmidt relation and its derivative. A matched per-setting Gaussian sampler and the same exact kernel help separate sampling effects from the value of the relation. The MNIST 16,384- and 262,144-shot intervals and all five compact language intervals were inside their practical margins. The nominated 65,536-shot MNIST interval excluded a material loss and extended slightly above the opposite margin. [Frozen protocol](../../../research/protocols/SHOT-002-T1.md) · [Evidence index](../../../research/evidence/SHOT-002-T1.json)

## Quality and optimizer movement

The compact MNIST student used the shared frozen ten-epoch teacher, 128 minibatches of 16, and the same 2,048 development rows across eight paired seeds. Exact CE/output KD and student training tapes match APX-002. The language pilot reused its six-layer, width-64 APX-002 student, eight updates on 368 fit tokens and 552 disjoint development tokens per seed across three seeds. Its anchor is CE only and its fixed teacher supplies cached GPT-2 hidden features. Each relation arm shares its domain's anchor objective and adds weight .025. All 11 exact same-kernel primary runs matched APX-002 replay states, tape identities and development aggregates exactly. [Independent tape and shot-count check](../../../artifacts/shot002-t1-analysis/independent-counts.json)

Positive differences favor the sampled result. Intervals for the five physical-route doses are simultaneous 95% within each domain. The practical margins are ±1 accuracy point and ±.02 nats per token. The table's shot costs are modeled preparations per full sampled fit, averaged over its seed tapes. [Quality and update curves](../../../artifacts/shot002-t1-analysis/training-quality.png) · [All paired contrasts](../../../artifacts/shot002-t1-analysis/summary.json)

| Domain | Shots per setting | Difference vs exact [interval] | Relative first Adam update difference | Modeled shots/fit | Practical result |
| --- | ---: | ---: | ---: | ---: | --- |
| MNIST | 64 | +1.398 [-2.571, +5.367] | 10.645% | 5.070 M | Unresolved |
| MNIST | 1,024 | +0.812 [-1.518, +3.141] | 5.045% | 81.127 M | Unresolved |
| MNIST | 16,384 | +0.055 [-0.477, +0.587] | 1.575% | 1298.031 M | Inside margin |
| MNIST | 65,536 | +0.134 [-0.782, +1.051] | 1.252% | 5192.122 M | Excludes material harm |
| MNIST | 262,144 | +0.067 [-0.354, +0.488] | 0.627% | 20768.489 M | Inside margin |
| WikiText-2 | 64 | -0.000412 [-0.000530, -0.000294] | 5.912% | 0.270 M | Inside margin |
| WikiText-2 | 1,024 | -0.000097 [-0.001050, +0.000856] | 2.649% | 4.325 M | Inside margin |
| WikiText-2 | 4,096 | -0.000031 [-0.000238, +0.000175] | 1.818% | 17.302 M | Inside margin |
| WikiText-2 | 16,384 | -0.000009 [-0.000048, +0.000030] | 1.231% | 69.206 M | Inside margin |
| WikiText-2 | 65,536 | +0.000004 [-0.000126, +0.000135] | 0.904% | 276.824 M | Inside margin |

For MNIST, the SHOT-001 nominated dose was 65,536. The sampled-minus-Gaussian contrast was -1.385 [-4.715, +1.944] accuracy points, using a nominal 95% interval. Exact relation versus the ordinary output-loss anchor was -1.434 [-4.609, +1.740] accuracy points. The corresponding classifications were unresolved and unresolved. [Seed-level outcomes](../../../artifacts/shot002-t1-analysis/summary.json)

For WikiText-2, the SHOT-001 nominated dose was 16,384. The sampled-minus-Gaussian contrast was -0.000036 [-0.000104, +0.000031] nats/token, using a nominal 95% interval. Exact relation versus the ordinary output-loss anchor was -0.000441 [-0.000618, -0.000264] nats/token. The corresponding classifications were inside margin and inside margin. [Seed-level outcomes](../../../artifacts/shot002-t1-analysis/summary.json)

## Repeated-tape cache trial

Four paired MNIST seeds repeated each of 32 distinct minibatches for four consecutive updates. Target-only cache kept the measured teacher residual blocks and sampled each student state afresh. Teacher-and-student reuse kept the first measured student loss and derivative within each block. Later updates injected that stale derivative through the current feature Jacobian. All four named arms received 128 optimizer updates. The reported differences use nominal intervals and the exact arm of this repeated tape. [Cache contrasts](../../../artifacts/shot002-t1-analysis/summary.json)

| Cache policy | Modeled shots/fit | Share of cold | Difference vs exact [95% interval], points | Mean maximum angle drift |
| --- | ---: | ---: | ---: | ---: |
| Cold Pauli counts | 5199.10 M | 100.00% | +0.012 [-0.396, +0.420] | 0.00000 |
| Teacher measurement reuse | 4605.74 M | 88.59% | +0.000 [-0.628, +0.628] | 0.00000 |
| Teacher and stale student reuse | 1299.78 M | 25.00% | -0.305 [-0.693, +0.083] | 10.90819 |


## Resources and replay

The simulator drew count means directly, with the same covariance from shared endpoints as the ideal first-wire measurements. It executed both signs of all four rotation occurrences under its registered model. With N distinct participating rows and indicator I for any self pair, its cold budget is q times 3N(10+I) student settings plus 3N(1+I) teacher settings, where each setting count is normalized to q shots. The matched Gaussian has the same conditional per-setting variance and row/block reuse. Exact parity, detached-student rejection and cache controls ran before training. Physical shots and official protected scoring were zero. The paired thresholds apply to these learning doses, feature tapes and cohorts. Reusing the teacher cache on unchanged tape has a different error structure from repeated acquisition, and stale student reuse changes the optimization intervention. [Independent accounting](../../../artifacts/shot002-t1-analysis/independent-counts.json)

| CPU run | PID | Wall seconds | CPU seconds | Peak resident bytes | Exit |
| --- | ---: | ---: | ---: | ---: | ---: |
| mnist | 23688 | 2451.61 | 1080.69 | 530,079,744 | 0 |
| wikitext | 17988 | 376.38 | 169.50 | 1,170,374,656 | 0 |

Execution and result hashes are in the evidence index. Replay from the recorded workload commit with fresh raw directories. The plotting and Student-t reducer use the host's existing SciPy/Matplotlib. Independent scientific review remains pending. [Worker handoff](../HANDOFF.md)

~~~powershell
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/experiments/shot002/run.py --domain mnist --canonical C:/Users/Ryaan/Desktop/qrkd --output artifacts/shot002-t1-mnist-replay --wall-minutes 400
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/experiments/shot002/run.py --domain wikitext --canonical C:/Users/Ryaan/Desktop/qrkd --output artifacts/shot002-t1-wikitext-replay --wall-minutes 79
~~~
