# Corrected packed GPT-2 evaluation

The independently verified movie and article ledgers place IMDb row 16 in excluded known overlap. Among 68 IMDb reviews eligible in both the original development file and the corrected development lane, the first physical row is 4490. It is a review of tt0318974, spans 349 GPT-2 tokens, and supplies 14 scored targets from its first 15 tokens. The six selected excerpts have six distinct corrected components. We rechecked their canonical text hashes and tokenized them from the pinned vocabulary. The prior source audit independently joined Stanford review bodies to its URL lists and matched all 50,000 rows. [Movie custody review](../proto001/imdb_subject_results.json)

We obtained the context and target for every owned token directly from each document using context length 12 and stride 5. We made a fresh stock Transformers 4.51.3 GPT-2 FP64 forward for each of those 93 prefixes with one CPU thread. The largest difference across all 50,257 vocabulary coordinates of any owned prediction versus the archived packed row was 6.68e−13. Every training and development target had exactly one owner. Recomputed packed NLL totals were 355.8544245742 over 54 train tokens and 222.4664086719 over 39 development tokens.

The packed versus segmented maximum logit residuals in FP64 were 1.56e−13 and 1.42e−13, within the frozen 1e−9. The historical FP32 route exceeded its frozen 2e−4 cutoff with 3.97e−4 and 3.66e−4. Reconstructing the raw stored intervention tensors gave zero neighbor, future and pad interference in both dtypes. The incomplete public padding mask changed an owned FP64 NLL by 13.1841 on training and 8.4136 on development.

This recommendation covers the corrected six excerpts, the native segmented default and the opt-in CPU eager FP64 packed implementation. The sample assesses evaluator correctness. It provides no protected or corpus-wide model outcome. Earlier row-16 outcomes carry their original source-group defect. Revised groups address known content, movie and article provenance. Public pretraining overlap remains unknown.

From the reviewer checkout, run the project environment with the two indicated artifact directories. The 93 forward passes use the local frozen checkpoint without network access.

```powershell
& C:/Users/Ryaan/Desktop/qrkd/.venv/Scripts/python.exe -s -B -X utf8 workstreams/reviewer/eval001_g2/verify.py C:/Users/Ryaan/Desktop/qrkd/artifacts C:/Users/Ryaan/Desktop/qrkd/artifacts/EVAL-001-G2-20261122
```

The initial run read the producer's identical retained output directory while the canonical copy completed. The numerical results are in [results.json](results.json).
