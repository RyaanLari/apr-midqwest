# Independent IMDb review-subject custody check

The original Stanford archive's four source URL lists supplied a movie identifier to each of the 50,000 original review files. All 50,000 review-byte digests matched the pinned text-column mirror with exact multiplicity in its own published split. The 7,036 unique subjects include one title shared by the two published partitions. I constructed an undirected content–subject graph and traversed its connected components. The 49,582 normalized content groups yielded 6,972 complete components. The graph's per-row movie provenance, component identifier, lane assignment and ordered selected lists agreed with the revised release for every physical row. Training takes priority over overlaps. Of 2,461 preliminary development reviews, 2,393 are excluded, leaving 68 eligible and 35 selected. Another 228 published test rows belong to prior eligible components and are excluded. Selected train, dev, REP, core, extension and transfer review counts are 1,604, 35, 10,281, 187, 218 and 189.

This recommendation approves the movie/content-group allocation for P1. The independent script reads just the mirror's text column, ignores the rating part of each archive name and never runs a model. The earlier V1 text-only receipt is retained. Reviewer iteration first detected a row-schema discrepancy because a minimal expected row lacked its source provenance. The corrected checker verifies every returned provenance array directly from the original URL lists and exact bytes. The review establishes zero protected releases. Reviewer identity, public-pretraining exposure and potential qualitative overlap across otherwise distinct movies are outside this grouping.

```powershell
$store = 'C:/Users/Ryaan/Desktop/qrkd/artifacts'
$source = "$store/proto001-imdb-movie-groups-v2"
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/proto001/verify_imdb_subjects.py "$source/aclImdb_v1.tar.gz" "$store/spec002-language-sources-20261122T045645Z/raw/imdb-train.parquet" "$store/proto001-group-ledger-v1/official-text-sources-a2/imdb-test.parquet" --candidate "$source/ledger"
```
