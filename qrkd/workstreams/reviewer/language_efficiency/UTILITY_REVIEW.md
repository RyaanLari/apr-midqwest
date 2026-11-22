# Independent W2-LU1 outcome review

Raising the exact R1 coefficient to 4 **increased development NLL by 0.05563 nats/token** against ordinary KD at seed 209837 after 127 matched updates. Perplexity rose by 5.72%. All 28 articles had higher NLL. Dropping the two articles with shared training passages gave +0.05554 nats/token on the remaining 115,741 targets.

| Method | Mean NLL | PPL | Difference from ordinary KD |
| --- | ---: | ---: | ---: |
| Ordinary KD | 8.27445215 | 3922.3732 | — |
| Ordinary KD + R1 at 0.025 | 8.27446480 | 3922.4228 | +0.00001265 |
| Ordinary KD + R1 at 4 | 8.33008427 | 4146.7670 | +0.05563212 |

The original coefficient fell within the prespecified ±0.02 practical band. The strong-minus-original difference was +0.05562. For strong R1 minus ordinary KD, the leave-one-article-out range was +0.05494 to +0.05629 and the descriptive whole-article bootstrap interval was +0.05246 to +0.05942. These quantify variation across the public development articles with the training seed held fixed. [Independent article calculations](utility_return.json)

The three arms had the same initial student and teacher, fit order, 32,976 owned training targets and 118,080 scored targets per arm. All 381 charge records matched applied updates. The peer measured 181.063 seconds for the complete process on one RTX 4070 Laptop. The terminal compact evidence binds original per-article NLL and checkpoint identities. The detailed training journal hashes allow a later check of individual optimization terms. [Signed review and verification command](UTILITY_REVIEW.json)
