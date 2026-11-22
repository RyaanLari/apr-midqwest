# W2-EARLY32 six-pair enrollment

Six fresh masters were registered in this order for a fixed 32-update, exploratory comparison. For each pair the two arms share the same native initial-model and dropout streams. The two treatments are ordinary KD and row-L2/R1 at λ=.025. The first arm alternates by position.

| Position | Master seed | First arm |
|---:|---:|---|
| 1 | 1147509026 | Ordinary KD |
| 2 | 1052284897 | Row-L2/R1 |
| 3 | 1342834813 | Ordinary KD |
| 4 | 1282219695 | Row-L2/R1 |
| 5 | 629210664 | Ordinary KD |
| 6 | 765272615 | Row-L2/R1 |

All six first draws passed the exclusion test. Each of the 18 master/init/dropout IDs has a distinct low-32-bit projection disjoint from the corresponding projections of the 1,740 known historical or conservatively excluded IDs, including all earlier P8 and reserved C seeds and streams. The output uses native unsigned 64-bit stream values. Parse them with integer-preserving software. Undeclared external enrollment falls outside this census. [Exact roster](roster.json) · [Exclusion sources](inventory.json)

**Fixed dose.** The first 32 logical B4 updates exactly reproduce the original seed-209837 fitting order and its 128 physical B1 windows. Each arm presents 8,365 distinct training-owner keys. The candidate has 128 ordered first-window edge occurrences, including the repeated 01 edge in each of the 32 groups. The original development owner digest identifies the same 28 WikiText-2 articles and 118,080 targets used by the previous comparison. The primary comparison of these new seeds is at exactly 32 updates; it has a separate enrollment and interpretation from the earlier 127-update confirmation. [Prefix evidence](tape.json)

| Receipt | SHA256 |
|---|---|
| Roster file | `4d1ee54842b1627d6c900aecc04a7f60199ad1b59f6ec5715bd4f1b6cdf1f44f` |
| Canonical roster body | `9cdeb50df04fa28cfba70cc0e20d98897bf159bcb661b5a269bfa1ef6ae13107` |
| Tape file | `503f375bed759afab5ccd39051c54cb236bec7dc437149c6ea480c31b06f1d11` |
| 32 ordered B4 groups | `49de950a17afd4aa249902b4f2f1d97ac49faf5acd91a71837dca148debb710f` |
| Ordered fit owner keys | `0c9bdf54184972d14f9f6b580a2df30b0156795f7b30241a5e297e162b058f06` |
| Ordered absolute predictor pairs | `adf7e21a0b61f58753ea47d8c25983b06af35467221e09810791e303b7c71a80` |
| Tiny native state witness | `45653645bb63ba12af96367cbaec7ea0ce3ffeab06f392c98864858e0b6f01be` |

**Verification.** Fresh execution of the original native GPT-2 initialization function on a 1,136-parameter scratch configuration produced identical state bytes in both arms of each seed and six distinct states across seeds. All twelve constructions preserved the external CPU generator. After native dropout seeding the state bytes and a 32-uniform-draw witness matched within pairs. The probe used one CPU thread on logical CPU 6, with zero model forwards, optimizer updates or CUDA initialization. The real run must also attest the actual 30.3M-parameter model and device stochastic state on each paired cold entry. Independent reviewer 874876e58b9045a0ccbf2e85cc8505d2c4844f8d reproduced all six masters, twelve stream values, all fitting-owner and pair counts, and checked 135 further historical aliases. [State witness](paired-state.json)

Reproduce all frozen bytes from the repository root with `python -B workstreams/tensor_networks/language_early32_roster/generate.py`. The optional local Torch verification uses `.\.venv\Scripts\python.exe -B workstreams\tensor_networks\language_early32_roster\check_state.py`.
