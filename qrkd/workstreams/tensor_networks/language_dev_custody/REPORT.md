# W2-LU1 development population custody

The 28-article W2-LU1 population is the complement of the 32 M1 development articles in the published 60-article WikiText-2 raw **validation** split. The 28 contain 118,108 native GPT-2 tokens and 118,080 distinct next-token targets. Each article contributes one initial context token and owns targets at zero-based absolute indices 1 through length minus one. The 32 M1 articles account for the other 129,276 of 247,356 targets. The enrollment rule preceded this check. Retrieve it with `git show ad7130449f3609ba40058d5197e0de27c037b756:workstreams/reviewer/language_efficiency/W2_LU1_DECISION.md` from any campaign checkout. [Article IDs, digests, counts and sources](sealed.json)

## Identity and source

I reconstructed all 60 articles independently from the 3,760 physical rows of the pinned upstream validation Parquet. Every reconstructed article matched the released full development JSONL byte for byte at the text-field level, the expected one-based starting-row ID, the validation split field and its normalized content group. The original 32 matched the M1 native ordered ownership digest `4fceb36804ff38c7b0429c2c50556a247677d3a8ed3a1801468188c02f33d600`. The frozen native loader accepts the source label `validation` in its `dev` lane. A manuscript may accurately say **“WikiText-2 published validation articles, evaluated as development data”**. Describing these articles as originating in the published training split would misidentify their source. The presentation's existing wording “released WikiText-2 development articles” is consistent with the recorded provenance. [Registered release](../../../research/evidence/custody/v2/wikitext2/manifest.json) · [Native loader](../../../src/qrkd/comparative_language.py) · [Pinned upstream validation](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet)

| Population | Article count | ID matches | Group matches | Folded normalized whole-text matches | Title provenance matches |
|---|---:|---:|---:|---:|---:|
| M1 selected development | 32 | 0 | 0 | 0 | 0 |
| Selected training | 256 | 0 | 0 | 0 | 0 |
| Whole registered training split | 600 | 0 | 0 | 0 | 0 |
| Protected replication / core / extension / transfer | 21 / 20 / 12 / 7 | 0 | 0 | 0 | 0 |

Released fit and M1 development text also produced zero identical case-sensitive NFC/LF-normalized whole articles. The registered folded hash uses Unicode NFC, case folding and whitespace collapsing. The title check uses the released provenance keys. Protected comparisons used previously published IDs, component keys, normalized digests and title hashes only. These counts establish whole-article disjointness at the tested resolutions. [Custody intersections and checksums](sealed.json)

## What is fresh to this study

The new population is fresh **relative to the M1 32-article development evaluation**. All 60 validation articles were already released and enumerated by the REP-002 full-census protocol. An existing BANK audit identifies nine of the 28 as parents of development prefixes and seven different articles as parents of late prefixes. All 16 have the same complete-text digest as the corresponding historical records and exactly match each 24-token prefix. No candidate was a BANK fit or trajectory parent. The public teacher's pretraining provenance does not establish article-level exclusion. These records do not establish a globally unseen population or a protected confirmation result. [REP-002 protocol](../../../research/protocols/REP-002-L1.md) · [BANK parent audit](../../../research/evidence/custody/v2/wikitext2/bank-prefix-audit.json)

| Exact matched token span | Selected 256 fit articles as donors | All 600 fit articles as donors |
|---|---:|---:|
| 32 tokens | 402 target positions in 2 recipients | 437 in 3 |
| 64 tokens | 313 target positions in 2 recipients | 313 in 2 |

These are union counts of next-token positions strictly after the first token of a matching within-document window. Overlapping positions count once at each width. Source article boundaries remain intact. Restricted exact matches do not quantify memorization or require disturbing the predeclared population. [Earlier no-score span ledger](../transfer_overlap/raw_inventory.json) · [Independent recipient intersection](sealed.json)

## Frozen inputs and replay

| Identity | SHA-256 |
|---|---|
| Original upstream validation Parquet | 204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c |
| Full 60-article release JSONL | 754209fae56bde49e91cfd741861530c721589e29d9d515be806863f6de69a9c |
| Original M1 32-article release JSONL | 013deee580903b18f8360892026a7f64b5bd1a2abf187eaeccdf042697bb58ee |
| Native tokenizer JSON | 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6 |
| 28 lexical document IDs | cbe97eedaa6da952d7868d768998d04d8bb883f7d26c3a694c865336ae94de12 |
| 118,080 ordered document / absolute target-index pairs | 3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f |
| Complement compact UTF-8 JSONL, original field order and LF | 30ff2a4682d7277a83c94e74a02c98e5803d0e4903f0dd8899d7849fc62d1d0d |
| Recorded 28-article seal including input hashes and timing | 586ae456727884f020124c7512e0f81822a1d1fee131a5865a771570c63fd437 |

The order is lexical document ID, then ascending absolute target index. Tokenization uses the released GPT-2 tokenizer, NFC and normalized line endings, with special-token insertion disabled. List digests use compact UTF-8 JSON. The complement JSONL digest was computed in memory. The tracked manifest publishes IDs, hashes and counts without article text or model predictions. [Verifier](verify.py) · [Recorded per-article register](sealed.json)

Run from the role repository at verifier commit `e165e81f9aaec37369cee6bd6cf0bcc7827832db`, using the canonical artifacts and a fresh output directory. A one-core replay took 4.89 seconds inside the verifier. The first attempt treated M1's field `dev_document_token_counts` as raw tokens. M1 computes that field as length minus one. The corrected verifier checks the per-article target counts and the full independent ordered ownership digest. The registration rule and enrolled articles stayed fixed. The recorded wall time and execution commit can differ on replay.

~~~powershell
C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/tensor_networks/language_dev_custody/verify.py C:/Users/Ryaan/Desktop/qrkd $env:TEMP/w2-lu1-custody-replay
~~~

## Source and usage terms

The project acquisition receipt pins Salesforce/WikiText at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The card attributes the corpus to selected Wikipedia articles and cites Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, *Pointer Sentinel Mixture Models*. Its license metadata lists CC BY-SA 3.0 and GFDL. Its licensing section links CC BY-SA 4.0. Preserve both declarations, upstream and Wikipedia attribution, and this article reconstruction record with any permitted redistribution. This handoff distributes only custody metadata. The exact validated local source card has SHA-256 `d5aabf145d341366745ac703b5844c442c143943b6c77929481395c822b1c28c`. [Pinned dataset card and licensing section](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md#licensing-information)

Independent custody sign-off by native tensor-networks investigator `01a20188-ec3f-7161-b572-9759c91b1095`. The exact 28-article development roster satisfies the registered population checks. Training efficacy, upstream teacher exposure, protected split contents and model scores are outside this assessment.
