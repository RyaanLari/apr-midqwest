# PROTO-001 / SPEC-002 · Train/development passage overlap

22 November 2026 UTC. The tensor-networks workstream audited the six released train/development text corpora before any transfer scoring. Two exhaustive algorithms found zero matching 32- or 64-token windows in the 12 cross-corpus lane pairs formed from WikiText-2, PTB and IMDb. **Every corpus contained a within-corpus train/development match at 32 tokens.** These are observations under the pinned GPT-2 tokenizer and document boundaries. Native independent review is pending. [Protocol](../transfer_overlap/PROTOCOL.md) · [Observed results](../transfer_overlap/observed.json)

## Targets reached by exact spans

An owned target has a unique key consisting of its canonical document and zero-based token index. For each L-token exact match, the predictable interior comprises its final L−1 tokens. The completion is its last token, with L−1 shared preceding tokens. A position is counted once regardless of overlapping windows or the number of donor documents. Models can have additional, different preceding context. The target count is for a complete traversal of the named roster. No training dose, exposure coefficient or scoring effect can be inferred.

| Full recipient development set | Owned targets | L | Distinct matching windows | Owned interior targets | Full-length completions | Recipient source groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WikiText-2 W2 | 247,356 | 32 | 290 | 589 (0.238%) | 290 | 6 |
| PTB | 84,788 | 32 | 10 | 40 (0.047%) | 10 | 1 |
| IMDb G2 | 20,976 | 32 | 48 | 108 (0.515%) | 48 | 1 |
| WikiText-2 W2 | 247,356 | 64 | 127 | 313 (0.127%) | 127 | 2 |
| PTB | 84,788 | 64 | 0 | 0 | 0 | 0 |
| IMDb G2 | 20,976 | 64 | 1 | 63 (0.300%) | 1 | 1 |

The table uses unique normalized documents. Counting each physical development row gives the same affected numerators. The full physical PTB denominator rises to 84,945. The other full development denominators are identical under both weights. Complete counts cover every donor/recipient direction, both widths, all training corpora combined, P1-selected donors/recipients, and the full-donor to selected-recipient comparison. [Owned-target union table](../transfer_overlap/target_union.csv)

The registered P1 subsets contain 129,276 WikiText-2, 842 PTB and 11,734 IMDb unique development targets. Within WikiText-2 the selected fit roster reaches **121 of 129,276 targets (0.094%)** on two selected development articles, including 31 distinct full-length completions. Using the full W2 training source reaches **152 (0.118%)** on three articles, including 32 completions. Every selected PTB and IMDb development target is clear of a 32-token match against all three released training sources. At 64 tokens, the three selected development sets are clear even against full training. The compact mask lists all 32 selected W2 development articles, the exact ordered intervals and their content/group fingerprints. [Coordinate export](../transfer_overlap/w2_p1_dev_ranges.json)

| W2 selected development article | Affected zero-based target intervals against P1 fit | Additional interval against full fit |
| --- | --- | --- |
| wikitext2:dev:row79 | [587, 619) | — |
| wikitext2:dev:row851 | [174, 210), [1112, 1165) | — |
| wikitext2:dev:row1796 | — | [84, 115) |

The trace identifies the six original EVAL-001 G2 excerpts by their stable document IDs, source groups and original target ranges. Re-tokenizing the full released documents reproduced every excerpt prefix. **None of the 54 fit or 39 development target indices intersects a matching span at either width.** In this case all six full source documents also had zero matches with any other released lane. This preserves the scope of the original evaluator check. [Identifier-only EVAL trace](../transfer_overlap/eval001_g2_trace.json)

## Passage identity and repetition

The primary census contained 67,544 distinct normalized documents within lanes and 10,612,268 tokens. The released full fit/dev rosters respectively contained 0/0 whole-document physical aliases beyond the first copy for W2, 980/9 for PTB, and 87/0 for IMDb. P1 fit contains one extra PTB and eight extra IMDb physical rows. There are zero shared whole normalized document digests across the six lanes. The source groups and physical/deduplicated target totals matched the prior REP-002 census in every lane. [Inputs and source hashes](../transfer_overlap/observed.json)

Of the 348 distinct 32-token sequences crossing any lane, 238 occur in exactly one registered source group on each side and only two groups across the six lanes. The remaining 110 participate in more complicated group repetition. At 64 tokens, 127 of 128 sequences occur in one group on each side. No matching sequence met either operational definition of formatting-heavy text or recurrence in at least ten corpus-qualified source groups. These rules can miss specialized boilerplate repeated a few times. Source-group independence supplies no evidence about independent authorship or why text was reused.

Adjacent windows often describe one longer passage. At 32 tokens, full W2 has 15 maximal aligned occurrence pairs, 14 distinct maximal sequences and ten article-group pairs, with longest length 138 tokens. PTB has one 41-token maximal sequence in one source-group pair. IMDb has four maximal occurrence pairs, two distinct maximal sequences and two movie-group pairs, with longest length 64 tokens. Selected W2 fit/development has four maximal alignments over three article-group pairs, longest 54 tokens. These descriptive counts coalesce neighboring exact windows on a common document-pair alignment. [Coalescing rule](../transfer_overlap/MAXIMAL.md) · [Raw file inventory](../transfer_overlap/raw_inventory.json)

## Verification and release implications

The primary scan enumerated 8,842,921 valid 32-token and 7,954,856 valid 64-token windows. It used rolling unsigned arithmetic only to propose candidates, then compared the full arrays of 16-bit token IDs. A forced-collision control verified that distinct sequences sharing a fingerprint were separated. A second implementation indexed literal token bytes for one complete lane at a time and scanned the other lanes directly. All exact keys and **every occurrence coordinate** agreed in all 15 lane pairs at both resolutions. A separate GPT-2 ByteLevel decoding reconstructed arbitrary bytes for each verified sequence, including tokens that cross a UTF-8 character boundary. The source tokenizer and input files matched the immutable release digests. [Direct byte verifier](../transfer_overlap/verify_bytes.py) · [Scope and retained ledger](../transfer_overlap/raw_inventory.json)

Both computations used logical CPU 6. The primary process took 289.15 seconds of shared-host wall time and peaked at 381.0 MB working set. The second implementation took 481.14 seconds and peaked at 615.8 MB. No model calls, GPU jobs, student predictions or protected source texts entered either scan. The raw corpus was never copied into the evidence archive. It contains only source references, hashes, coordinates and counts. Both checks were implemented in the producing workstream. Separate native review is still required.

For any prospective transfer release, apply the same donor/recipient check to the exact newly authorized material using its immutable pre-scoring identities. For within-W2 analyses on the existing P1 development cohort, the full denominator and the accompanying pre-outcome masks permit a paired sensitivity that excludes exposed target indices under either donor scope. Corpus-wide 32/64-token absence cannot establish absence of shorter phrases, retokenized or paraphrased passages, overlapping source-model pretraining, or duplication in a future protected lane. No frozen populations or existing scientific outcomes were changed. [Replay instructions](../transfer_overlap/HANDOFF.md)
