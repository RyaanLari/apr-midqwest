# Independent review of SPEC-002

The target was `9113bbb85df5db1081220b957557a405e6d4fdec`. I recommend acceptance of the model-independent evaluation protocol. The scorer's total negative log likelihood, token count and perplexity agree with a calculation that starts from absolute token offsets in each document. A04 still needs evidence from the deployed model adapter under EVAL-001.

## Independent calculations

The reviewer checker constructs five-class likelihoods from integer weights depending on the complete visible prefix. For a target at offset `i` and context width `C`, the first window ending strictly after that offset has exclusive end `min(document_length, C + stride * max(0, ceil((i+1-C)/stride)))`. The reference calculated every target probability directly from that window in document order. The subject generated its own packed rows and attention masks. Its logits followed the visible positions in those masks. The checker also compared every attention row to its expected contiguous segment-local prefix, reversed scored targets, and formed uneven batches.

All 168 configurations agreed over 3,066 scored predictions. They cover context widths 2–7, all legal strides at those widths, both packing modes, and four combinations of BOS and EOS with a shared BOS/EOS/PAD ID that also occurs in ordinary content. Empty and one-token documents were included. The largest absolute error across token NLL, total NLL and PPL was 7.11e-15 with a 1e-12 tolerance. Duplicate or missing coverage, an empty evaluation set, a Unicode-equivalent cross-split duplicate, and mismatched corpus keys were rejected. Three matched corpus PPL ratios averaged to four. [Independent results](../checks/spec002_results.json)

I separately counted unique nonempty canonical-text hashes in the six supplied public train/development files, checked that source-group and text-hash sets were disjoint across the supplied splits, and reconciled counts with the evaluator. WikiText-2 yielded 624/60 eligible train/development documents, IMDb 22,452/2,452, and PTB 41,010/3,354. Across those corpora the evaluator removed 5, 96 and 447 same-split duplicates, respectively. These counts are after the documented public data preparations. The checker verified all 80 retained file entries across five ledger snapshots, including earlier preparation attempts. The separate source packet provides offline tokenizer identities and six authentic tokenization examples. [Source inventory](../../classical_baselines/language_sources/README.md)

## Replay and disposition

Run `<python> -s -B -X utf8 workstreams/reviewer/checks/spec002_reference.py C:/Users/Ryaan/Desktop/qrkd` from this repository. The run used the canonical project Python and reviewer code commit `b306aad002b0f45d1855b6d2cd0e2face79007bc`; it reads the frozen producer Git blob and the retained data in the supplied checkout.

The corpus checks cover the supplied train and development identifiers. IMDb movie IDs, original-author tokenization and masking, final held-out splits, checkpoint-specific attention behavior and model PPL remain outside the evidence. The next verification is the EVAL-001 model path, with a packed/unpacked comparison for any adapter claiming packed support.
