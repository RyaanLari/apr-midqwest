# CTRL-001 D1 WikiText-2 fit-only control fixture

2026-11-22 UTC. The same four C03 target operators used for MNIST passed a real WikiText-2 fit-only fixture. All five branches used the same task and genuine output-KD tensors. All relation-only feature and embedding gradients were live. The genuine relation hook exactly replayed the original BASE relation value and embedding VJP. The closed W2 selection guard was verified before the fixture. The anchor uses the already-executed R1 slot 0 solely to check the implementation before scientific training. [Frozen language fixture](../../../research/protocols/CTRL-001-PREP-D1-Language.md) · [Closed BASE language stage](BASE-002_D1_W2_stage1.md)

## Data, models and common signals

The pinned corrected WikiText-2 fit ledger supplied the first four windows of BASE seed 104729's exact tape at context 128 and stride 64. Their 319 absolute target owners passed independent shift and uniqueness checks. The first window supplied the native four final-layer token keys and 32-bin features. The native relation tape repeats (0,1) at occurrences 0 and 2. Both occurrences received the same target in every branch. The projected ordered covariance has exactly equal rows and columns for those two occurrences.

The genuine frozen public GPT-2 teacher uses 124,439,808 parameters at width 768 and depth twelve. The frozen random control has the same architecture with an independently seeded tensor identity. The initial six-layer width-384 student uses 30,339,456 parameters and exactly matches the actual BASE initial tensor SHA. The selected raw public-model probe uses eight predictor rows and all 50,257 vocabulary columns. Student and teacher logits agreed exactly with their separate public input-ID forwards. The first row's random logits differed from the true teacher's by 99.7046 mean absolute units on that probe. Genuine output KD is shared across the four interventions.

The full owner-weighted task mean and T² KD mean were 10.8962059 and 6.23153925. Independent FP64 cross-entropy and KL arithmetic on the native logits agreed to a maximum absolute 1.083×10⁻⁶. The first-window task and genuine KD embedding VJP L2 norms were 0.555867 and 0.0891564. The other windows contribute their full common loss values. The embedding derivative probe is scoped to the first window, where the relation tape lives.

| Detached target | Within-tape target population variance | Relation feature VJP L2 | Relation embedding VJP L2 |
|---|---:|---:|---:|
| Genuine teacher | 1.76733×10⁻⁴ | 0.000904056 | 0.00902106 |
| Permuted item | 1.52913×10⁻⁴ | 0.000939365 | 0.00934225 |
| Training mean | 0 | 0.00597728 | 0.0585626 |
| Fixed random teacher | 4.45058×10⁻⁶ | 0.000707730 | 0.00704720 |
| Matched Gaussian | 0.00566962 | 0.00642319 | 0.0626929 |

The combined first-window embedding gradient matched the common task/KD gradient plus the weighted branch derivative to a maximum absolute 2.049×10⁻⁸ across controls. The structured and permuted R1 targets matched the independent FP64 circuit formula within 2.061×10⁻⁷. Every stipulated model tensor was unchanged after the test.

## Fit covariance and resource scope

A separate bank excluded every fixture document and used sixteen genuine teacher context forwards over 2,048 tokens. Its 160 canonical relation values yielded 64 ordered occurrences, including the same repeated edge. The collapsed mean was 0.88035526. The canonical covariance has rank six and four exact zero-variance self coordinates. Across 4,096 independently seeded draws, the maximum standardized mean error was 0.03875 and relative covariance error was 0.03393, within their frozen 0.08 bounds. The zero-variance directions stayed exactly constant, including the synthetic rank-zero case. Of 40,960 sampled coordinates, 4,658 were outside the fidelity interval and were kept as registered. Matching covariance alone leaves differences in higher moments and range.

The CPU3 numerical fixture took 137.135 active wall seconds and 73.391 process CPU seconds. The fit bank accounted for 31.141 wall seconds. The genuine common forward and its exact-logit comparisons took 17.565 seconds. The extra random teacher first-window forward and comparison of its logits took 1.569 seconds. These fixture numbers include diagnostic checks. The initial launch hit a local module shadowing error before any model or data ran. The corrected import order left all numerical settings intact and the source-scoped rerun passed.

The fit-only run executed zero optimizer updates and opened no development or protected payload. A complete, independently reviewed BASE-002 C01 selection and a separate authorization remain prerequisites for W2 C03 trajectory training. [Reproduction and evidence](../ctrl001/README.md)
