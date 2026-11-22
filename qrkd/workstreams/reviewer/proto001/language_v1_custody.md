# Historical P1 language ledger check

A text-only replay of source materialization, normalization, priority, salted ranking, and the eligible and selected lists matched every ordered lane in the first language ledger. The three sources had zero cross-corpus exact normalized-text groups in common. PTB had 627 training-source rows whose normalized group also appeared in official development. Train-first allocation here differs from the earlier SPEC-002 priority.

This check verifies Group Ledger V1 as implemented. The older WikiText parser can split one article at an inline title-like fragment, including raw train row 13398 within Somerset County Cricket Club in 2009. The IMDb mirror lacks the original title/movie identifiers. Group validity for any later language confirmation depends on the source-provenance amendment under review. No confirmation release was issued. The script passed with Anaconda's PyArrow reader and NumPy. It made zero model calls and selected only the text column from IMDb Parquet, leaving labels unread.

```powershell
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/proto001/verify_language_custody.py C:/Users/Ryaan/Desktop/qrkd/artifacts/proto001-group-ledger-v1 C:/Users/Ryaan/Desktop/qrkd/artifacts/spec002-language-sources-20261122T045645Z
```
