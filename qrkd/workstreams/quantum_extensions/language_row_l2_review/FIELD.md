# Initial student fit-only strength

The fixed coefficient .025 passes the registered CPU gate. The median row-normalized R1 gradient norm was **5.181%** of the ordinary CE+KD norm over all 30,339,456 unique student parameters. Each of the four anchors was inside the prespecified 1%–10% band.

| B4 index | Owned targets | Ordinary norm | Native R1 norm at .025 | Row-L2 R1 norm at .025 | Row-L2 / ordinary | Cosine with native R1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 319 | 5.9197 | 0.003205 | 0.47543 | 0.08031 | −0.8161 |
| 1 | 256 | 5.9035 | 0.007635 | 0.20569 | 0.03484 | −0.7066 |
| 2 | 256 | 6.4203 | 0.001209 | 0.44154 | 0.06877 | −0.5293 |
| 3 | 256 | 6.4053 | 0.003849 | 0.16068 | 0.02509 | −0.8802 |

Row normalization changed direction as well as magnitude. All four row-L2 gradients had negative inner product with the corresponding native R1 gradient. Cosines with the ordinary objective were small (−0.01269 to +0.00541). A single seed-matched learning fit is eligible for coordinator consideration under the separate device rules. These measurements do not resolve prediction quality.

The four initial seed-209837 B4s comprise 16 physical windows from training article `wikitext2:train:row23960`. Each ordinary gradient used every owned next-token position across all four windows, totaling 1,087 across the diagnostic. The two auxiliaries at each B4 shared the same first physical B1, four causal predictor anchors and four ordered edge occurrences with the native duplicate. A total of 16 forwards per role served all objectives. The source selected unique tied parameter objects, aggregated dot products in FP64 and accepted no missing model gradients on any measured anchor. We reconstructed each of the 16 identity/attention/owned-mask digests and the complete 127-step tape directly from the frozen input articles and tokenizer. The original vectors were reduced online. This review checks the parameter accounting, actor/source custody, finite Gram matrices, scalar objectives, norms and gate arithmetic. The raw hidden-state VJP comparison used separate historical fitting banks.

The CPU8 job completed in 46.312 seconds externally and 30.559 seconds inside the gradient function, with 2,427,543,552 peak job-committed bytes. Original student and teacher fingerprints and the clean parameter-gradient buffers passed their post-checks. The job performed zero updates and no development scoring. This CPU FP32 result measures one initial student and one article.

The full-circuit epsilon stress case used four FP64 student rows with binned norms 0, .5ε, ε and 2ε. All four had nonzero raw signed VJPs. Maximum fidelity error was 5.56e−17. Multiplying the row adjoints by ε, the largest discrepancy against the independent analytic formula was 2.78e−17 for signed values or 2.17e−19 for the weighted Huber. [Epsilon evidence](near_zero.json) · [Source review](REPORT.md)

Reproduce the receipt check from the research root with `.venv/Scripts/python.exe -s -B -X utf8 workstreams/quantum_extensions/language_row_l2_review/field.py --canonical C:/Users/Ryaan/Desktop/qrkd --field-commit be3c3b34bfd90121c2398ecb48a1357043f10746 --field-path handoff/language-minilm-v1/peer/w2-l2-r1-pre/native/calibration.json`. Run `custody.py` to compare all six returned original files, the observer and the four executed source blobs. The numerical replay was frozen at `962e3f5`. [Parameter receipts](field.json) · [Original-byte custody](custody.json) · [Independent decision](FIELD_REVIEW.json)
