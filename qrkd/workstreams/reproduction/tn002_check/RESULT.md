# TN-002 independent corroboration · 2026-11-22 UTC

The bound holds for the written open path from a product input. Across physical cut c, the exact state Schmidt rank is at most 2^min(r,c,n−c) after r rounds. The two control branches of the only crossing CNOT per round double the number of product terms at most. At fixed r, an exact MPS representation needs O(n 4^r) entries. Standard adjacent factorizations take O(rn 8^r) fixed-precision arithmetic operations plus feature processing. For an ordinary squared global overlap, omitting the shared final staircase yields branches with r−1 crossings. The fully prepared state can need the larger bond. [Independent derivation](DERIVATION.md)

The proof and executable were committed at `dc5c987adaf3c4d3264b67fdc36a49725e2759b1` before reading the tensor-network producer's proof. The numerical check builds a dense integer 16×16 round matrix with a cumulative-XOR basis permutation and four fixed rational Ry rotations. Rational elimination identifies ranks without choosing a numerical threshold. All state norm checks passed; a second calculation expanded all 24 terms of each middle determinant and matched elimination exactly. [Independent construction](check.py) · [Retained exact amplitudes and determinants](witness.json)

| Four-wire case | Exact ranks, cuts 1,2,3 | Middle determinant of unnormalized amplitude matrix |
| --- | --- | ---: |
| Product input | 1,1,1 | 0 |
| Open, one round | 2,2,2 | 0 |
| Open, two identical rounds | 2,4,2 | −22166071434740478690911025000000 |
| Open plus CNOT(3→0), one round | 2,4,2 | 1362802163982336 |
| Two independent long links, plus/plus/zero/zero input | 2,4,2 | 1 |

The two-round example rules out a uniform cap of two for the full revised fidelity state. The additional-edge examples isolate why physical cut crossings matter. Comparing the proof at producer commit `273f515b7b19e23c8b9870f2338e5176452173c1` after execution showed agreement on the full state, shared suffix, storage and update counts. The producer also tests larger depths/widths. I recommend acceptance of the **TN-002 theorem scope**. B03's separately validated exact MPS implementation, dense agreement and fixed-r width scaling remain outstanding. Input derivatives, finite-precision guarantees, author implementation and learning behavior were outside this check.

Reproduce from the repository root with `C:\ProgramData\Anaconda3\python.exe -B -X utf8 workstreams/reproduction/tn002_check/check.py`. Python 3.11.5, one CPU process/thread, standard library only, 0.22 s observed shell wall time. No GPU or paid resource. Tracked output working-file SHA-256 is `c865f9f81b6fd1e7f43fb404d28d8e20abaab24b9e87b053b36b4fa4ba67bc58`. Different platform newlines can alter byte hashes; compare parsed integer values.

**Vision source note.** S01 §4.1 and the available S02 index name VGG-style models and report MNIST parameter totals 6,690/1,725 and CIFAR-10 totals 277,610/79,946. Appendix C supplies feature shapes and student hyperparameters. The inspected records do not establish complete layer graphs, pooling/activation layouts, teacher initialization, pretraining seed or checkpoint identity. Changing a parameter-free activation preserves the parameter counts while changing the model. The pinned third-party vision code supplies its own choices. Label a locally trained model with its own architecture, teacher recipe and seeds. [Accepted version map](../../../research/specifications/source_audit/SRC-001-S1.md)
