# W2-COVER-R1 fit-only census retention

The full fit-only census reproduces the original summary digest and archives every physical window. All 127 native logical B4s contribute 508 distinct physical row records and 2,030 ordered pair occurrences. The ordered relation identity digest is e5f115bfaaaef3ff2c19e6e3b2677aeb27b4b9a9fa358859c10bec7987b3a36b. Fit targets sum to 32,976. The replay verifies the frozen native commit, train payload, tokenizer, tape, support adapter and position/tuple source. The census uses CPU-only token identities, with zero model forwards, optimizer updates or development reads.

Run from the experiments tree with the pinned native source and public fit-only paths.

~~~powershell
& $py -s -B -X utf8 workstreams/experiments/language_pair_coverage/census.py --base-root $nativeRoot --ledger $pinnedLedger --tokenizer $pinnedTokenizer --output $newCensusArchive
~~~

The original compact census has SHA-256 279cee4571dbbe56c6b1b7ee6bff93be79c1627c12e6543ed9db230c8ceba225. The expanded replay retains 229,183 bytes of JSONL window identities. Its files.json SHA-256 is 9aff9530fbf52626ee6739fea0e303bc43b9f453655e1023fb2c1e33fe8f72a3.

- [Original compact fit-only receipt](../../../artifacts/w2-cover-r1-fit-identity/census.json)
- [Expanded window ledger](../../../artifacts/w2-cover-r1-fit-identity-r2/windows.jsonl)
- [Expanded source and data provenance](../../../artifacts/w2-cover-r1-fit-identity-r2/census.json)
- [Archive contents and SHA-256 digests](../../../artifacts/w2-cover-r1-fit-identity-r2/files.json)
