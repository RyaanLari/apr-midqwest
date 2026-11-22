# Independent review of the Milestone 1 teacher-cache accounting

**Accept the training-tape counts, payload arithmetic and labeled timing projections** in ac10f9a6a5d264c0f7452f928d3fca96cc57ac54. No discrepancy was found. This review concerns exact cache accounting. It provides no measurement of a cached GTX or RTX training update. [Decision and immutable evidence hashes](REVIEW.json)

I independently retokenized the 15 visited W2 training articles with the recorded tokenizer. I verified the token digest of every scheduled physical window in each seed and its spelling-independent key of actual input IDs, position indices and masks. The two sets of checks agree on 948 unique inputs. Each of the 508 windows per seed was visited once per arm. Sixty-eight windows are shared between the seeds, leaving 880 keys with two visits and 68 with four. First-use capture could avoid 1,084 of 2,032 teacher forward calls. The real four fits used a live teacher. [Independent window identities and zero-based visit indices](window-keys.jsonl.gz)

| FP16 target | Distinct bytes to write | Peak live bytes | Bytes read on the 1,084 hits | Build-ahead reads across all visits |
| --- | ---: | ---: | ---: | ---: |
| Full final hidden vectors | 186,384,384 | 99,876,864 | 213,123,072 | 399,507,456 |
| Hidden vectors at owned predictors | 94,050,816 | 50,399,232 | 107,524,608 | 201,575,424 |
| Full logits at owned predictors | 6,154,572,734 | 3,298,065,368 | 7,036,281,542 | 13,190,854,276 |

The first/last lifetime calculation uses the actual order, KD and trig for seed 104729 followed by KD and trig for seed 104759. There were 121,344 distinct context positions and 61,231 distinct owned predictors. The relation anchors always target an owned predictor. The two trig tapes have 508 and 506 ordered pair occurrences respectively. An FP32 scalar per occurrence adds 4,056 bytes to an owned-logit cache when the relation values must also be served. Claims of numerical exactness require matching the teacher state, native precision and execution layout of every stored value. Filesystem, allocations and transfers add to the listed payloads.

The four last-checkpoint fit clocks were 288.2563, 266.5562, 279.8116 and 344.5897 seconds. Their sum was 1,179.2137 seconds for 131,234 owned predictor visits, or 111.2894 per second. Subtracting the sum from the previously independently measured 1,366.5940-second invocation leaves 187.3803 seconds outside those clocks. An extra 127 updates per arm at the same measured rate projects 19.65 fit minutes. Resume, scoring and changed workload or machine conditions require separate accounting.

The earlier CPU study provides its own empirical regime. Two short FP32 B4 batches occupied 713,182 serialized bytes, with 7.6653 seconds of cache-specific cold setup. Median file read and verified service took 1.11 and 86.70 ms. At the measured mean two-batch savings the cold break-evens were 4 uses for ordinary KD and 96 for full R2. The individual passes imply 3 and 6 for KD, and no finite crossing and 35 for R2. Those CPU measurements cannot determine an M1 GTX break-even or an R1 learning effect. [Full measurements, arithmetic and source hashes](observed.json)

The review used a separate implementation without producer function imports, opened only training inputs and journals, and performed no model operation. Verified schedule SHA-256 values are d1aa7aa48c27d5069a8e93afee940cfaf2c6941166e95bd856e8ca57ab910d6e and efed467e98fe96d0d0cb2b2ed56b009ab170d055ab7208e5884511d39cf6a6ac. The first-use and subsequent-use counts can be regenerated on CPU6 from the canonical artifact root using the following command. [Review implementation](review.py)

```powershell
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/tensor_networks/language_cache_review/review.py C:/Users/Ryaan/Desktop/qrkd artifacts/independent-cache-review
```
