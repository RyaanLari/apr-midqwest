# P8 fitting-signal CPU packet

W2-SMALL-R1-P8-FIT tests whether the fixed `.025` normalized R1 term was nonzero during the eight pilot fits and characterizes its pre-update objective magnitude. The method was frozen at `43407ad0d905a6d1b2ddf94600a7ff99a88d9d71` before any pilot fitting loss or signed development effect was inspected for this workstream. The fixed training witness has 127 logical B4 updates and 32,976 owned targets per seed. Across all eight seeds it expects 1,016 applied B4s and 4,056 ordered pair occurrences. The last interval contains the sole three-occurrence batch, step 112. [Frozen analysis](PROTOCOL.md)

## Peer execution

Use the completed original P8 output directory and first authenticate its raw `public-status.json` using the existing terminal custody receipt. A local digest helps verify transport after that identity is established. The script consumes the root's exact `fit-witness.json` and, in known roster order, reads only `escrow/seed-<id>/row_l2_sparse_r1/fit-attempts.jsonl` and `fit-receipt.json`. It opens neither ordinary KD journals nor any endpoint files. Use the original roster and the byte-exact count-lock blob below. Pin one peer logical CPU8 if the existing peer scheduling permits. Standard library only.

```powershell
python -s -B -X utf8 <bound-reduce.py> --pilot-root <original-p8-output> --roster <frozen-roster.json> --count-lock <frozen-count-lock.json> --expected-status-sha256 <authenticated-original-native-status-sha256> --output <new-fit-only-result.json>
```

- Reducer SHA-256 `b01f020ac8d317e74c9267cd77b5cec54515b00d7dc7b7eb8379c215d78acda0`. [Source](reduce.py)
- Count lock `babad63:research/protocols/W2-SMALL-R1-C-count-lock.json`, SHA-256 `1ac2946a8ec3ba43d9058ea12b4336663e435e4449eaabe36c3d5ecfd56f8610`.
- Original roster `139f918:workstreams/tensor_networks/language_small_effect_roster/roster.json`, SHA-256 `a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0`.
- Root training witness SHA-256 `837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791`.
- The original driver files are pinned to the verified source map at `1a6da8202b293373c2217439e9f437c4c02f0e92`.

Return only the aggregate JSON with its raw hash and the measured operational CPU/process receipt. Use a fresh output folder or filename. Leave raw journals, token keys, student/teacher binaries, and all scores in workstation custody. If any validation fails, preserve the original failure and return only its diagnostic and source/input hashes. The decoder takes no threshold, fit weight, seed count, window, or outcome flag.

## Local verification

The standard-library smoke test fabricated a complete eight-seed ledger with one physical overflow retry, and separately exercised a structurally empty graph. It confirmed the frozen step and target totals, native precharge arithmetic, deterministic ordered graph identity, exact-zero counts, all-scope pooled medians and refusal of a mutated native journal and a false skip. A local Windows command including startup and synthetic file creation took 5.41 seconds wall. Real workstation CPU work will be metered separately.

```powershell
python -s -B -X utf8 workstreams/classical_baselines/language_small_effect_fit_signal/smoke.py
```

The native pre-update Huber and ordinary CE+KD terms describe the fitting objective on the treatment trajectories. Neither model-wide gradient norms nor AdamW displacement are recorded in these journals. The receipt verifies applied steps and describes their scalar losses. Gradient direction, downstream utility and performance on other training tapes remain separate questions.
