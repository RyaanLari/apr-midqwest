# W2-FRESHDEV-PREP auxiliary development reservation

**28 published WikiText-2 training articles have been sealed for a possible future auxiliary development comparison.** They contain 119,053 native GPT-2 tokens and 119,025 distinct next-token targets. Each article starts with one context token and owns the remaining tokens in their original order. The ordered article-ID SHA-256 is `6958cf6d1f0baba7d3ec13a194c085343c0de5a676c36944a78be0f145236b95`. The ordered target-owner SHA-256 is `3bb7d9056456ef1e002f1f8c1a048f27c31183523297e29111de63cc1910efef`. [Article IDs, physical source rows, content and token digests](sealed/roster.json)

| Selection step | Articles |
|---|---:|
| Published corrected training source | 600 |
| Excluded by recorded training, development selection or diagnostic history | 279 |
| Additional exclusion from exact 64-token overlap | 1 |
| Eligible after external screens | 320 |
| Enrolled in precommitted hash-priority order | 28 |

The rule was frozen at `e7cd97d7f2e355e8f508a809c12cab63d08a6eb4` before candidate enumeration. Each eligible article ID was ranked by SHA-256 of its UTF-8 bytes prefixed by `W2-FRESHDEV-PREP-v1` and one LF. The top 28 passed the within-panel duplicate/overlap check, so no substitutions were needed. Their lengths range from 1,044 to 12,112 tokens. Future budget limits cannot justify selecting a shorter subset after outcomes. [Frozen rule](PROTOCOL.md) · [Exclusions and source fingerprints](sealed/exclusions.json)

### Prior exposure

The donor roster comprises 279 historical training articles plus all 60 consumed public validation articles. It includes all 256 corrected P1 fit articles, all 244 physical parents of the earlier 256 selected training entries, both validation selections, every BANK fitting, development, late and trajectory parent, the packed model fixtures, four actual G1 diagnostic fitting prefixes and the documented legacy-heading custody witness. Three mapped legacy train parents supplement the corrected 256. The aggregate also includes the remaining earlier diagnostic or BANK parents. Absence from the fitting tape of a particular W2 student alone was insufficient for entry. [Exact reason-to-article mapping](sealed/exclusions.json)

For each candidate, the search compared ID, source component, case-folded whitespace-normalized whole content, NFC/LF exact whole text and recorded article-title provenance with prior donors. Two already published combined public custody registries also allowed checks against occupied replication, core, extension and transfer identities, folded content, components and title metadata. The v1 rows lack a title field, so their public split-qualified crosswalk supplies the corrected parent's title digest. There were zero protected-metadata intersections among the 600 training candidates. Reserved text and protected token spans were never opened. These checks apply to the identity fields those registries actually publish. [v2 public custody manifest](../../../research/evidence/custody/v2/wikitext2/manifest.json) · [v1 public custody manifest](../../../research/evidence/custody/v1/language/language-manifest.json)

### Exact-span and source verification

The search evaluated 2,598,910 article-bounded 64-token windows over the 600 training and 60 validation articles. Polynomial fingerprints produced 167 cross-document candidate buckets. Exact token-byte verification recovered 167 distinct shared spans across four article pairs. Five training articles shared an exact span with a historical donor. Four were already excluded by historical membership. The additional exclusion was `wikitext2:train:row16631`, with 29 distinct matching 64-token sequences against enrolled donor `wikitext2:train:row36566`. An independent direct-byte lookup of all 117,268 distinct selected windows found zero shared 64-token sequences against all 339 historical WikiText donor articles and zero between distinct selected articles. The reviewed cross-corpus census also yielded zero selected matches against enrolled P1 PTB/IMDb fit or development records. A forced fingerprint collision and a synthetic cross-boundary near-match exercised the byte and boundary checks. [Measured checks](sealed/checks.json) · [Exact matching and independent byte check](spans.py)

A separate reader located all 600 article boundaries afresh in the pinned upstream **training** Parquet, using the original 36,718 physical rows. It independently reranked the 320 eligible IDs, reconstructed all 28 selected article texts, reproduced all exact text and token-ID hashes, and streamed each ordered [article ID, target index] into the owner digest. The input came from Salesforce/WikiText raw-v1 at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The release derives from Wikipedia; the project source record preserves the dataset card’s license declarations. The emitted roster contains identifiers, token counts and digests. [Independent upstream replay](sealed/upstream.json) · [Data acquisition and attribution](../language_dev_custody/REPORT.md) · [Upstream source](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet)

### Scope for a future comparison

The official 60-article validation population is exhausted. This separate panel has **published training provenance**. The whole 600-article source was already tokenized for the REP-002 census and is enrolled for a possible full-corpus reproduction. The reproduction and experiment owners reported no scientific REP-002 fit; the registered preparation record describes the same state. A future student fitted on that full source would have trained on these articles. The public teacher's pretraining membership and unrecorded model access cannot be established. Shorter exact excerpts, near-paraphrases and protected-token overlap also remain unresolved. An independent custodian must reconcile any intervening training/diagnostic access and confirm the proposed learner population before authorizing scoring. This reservation supports an auxiliary comparison against the named capped W2 training lineage only. It changes no official or P1 population. [REP-002 registration](../../../research/protocols/REP-002-L1.md) · [REP-002 preparation status](../../reproduction/reports/REP-002_prereg_L1_20261122.md)

### Replay

The enrollment ran on logical CPU6 in 21.85 seconds with a peak 166,711,296-byte working set under commit `f2ad00670ae5c1a72234c6aeae8262413beb378f`. An earlier attempt at `8f45628` stopped on the legacy registry's missing title field before ranking or writing a roster. The fix used the existing public parent-title mapping and preserved the original rule. The upstream verification ran from `64c7e63`. Across both runs the number of model calls, scores and protected payload reads was zero. The canonical roster file SHA-256 is `dbda68f9c477ba16f4d7a71124ad15c9b96072e1b64c3540d38454296e1609af`. The exclusion receipt SHA-256 is `6f3f8f24d1053b912120e74edc40545913cdb215c2fc0035627ac6605ca33c7e`.

From this directory, supply the public artifact root and a new output location.

```text
python -s -B -X utf8 reserve.py C:/Users/Ryaan/Desktop/qrkd/artifacts NEW_OUTPUT --cpu 6
python -s -B -X utf8 check_parquet.py C:/Users/Ryaan/Desktop/qrkd/artifacts NEW_OUTPUT NEW_OUTPUT/upstream.json --cpu 6
```

Source verification and non-scoring sign-off by native investigator `01a20188-ec3f-7161-b572-9759c91b1095`.
