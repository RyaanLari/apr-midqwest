# U0002 · Source versions change the fidelity circuit and reported results

Recorded 2026-11-21 in America/Chicago. The coordinator accepted `SRC-001` and marked `A01` supported for the documentary source map at `8536b1f88923cbc71af4d002312c36d563ef1396`. The original arXiv and indexed OpenReview manuscripts now have distinct identities for both their written circuits and their reported results. [Source map](../../research/specifications/source_audit/SRC-001-S1.md) · [A01 review](../../workstreams/reviewer/reviews/A01_S1.json)

## Reported results and arithmetic

The source audit compared 192 fields per version across main Tables 1–4, including aggregate fields and dashes. **52 of 192 fields changed.** The changes occur in the two vision tables and the language fidelity table. The language projection table has zero changed fields. The independent reviewer cross-checked 67 selected cells and replayed the full extraction. The reporter also replayed the extraction from the retained canonical inputs and matched the retained JSON. [Audit manifest](../../research/evidence/SRC-001-S1.json) · [Independent task review](../../workstreams/reviewer/reviews/SRC-001_S1.json)

Table 3 of the indexed revision gives QRKD-Q a teacher-normalized average perplexity of **1.4007**. Nearby prose repeats **1.4015**, the value in the arXiv v1 table. QRKD-Q names the ablation that keeps the quantum relation loss alongside task and output distillation terms. The revised full QRKD fidelity row reports a normalized average of **1.7448**, compared with **1.4760** for classical relational distillation (RKD). Lower perplexity is better. Any reproduction target needs the exact version, table, and loss variant. [Independent reading](../../workstreams/reviewer/reports/SRC-001_independent_source_reading.md) · [Transcribed revision cells](../../workstreams/reviewer/src001_revised_cells.json)

Across both versions, **4 of 200** checked averages, gaps, or gains were incompatible with calculations from the displayed values at their source precision. The audit allowed for rounding of the inputs. These are disagreements in the printed data, and the seed-level results required to diagnose them are unavailable. [Independent arithmetic output](../../workstreams/reviewer/src001_checks.json) · [Raw comparison ledger](../../research/evidence/retained/SRC-001-S1-20261121.json)

| Version and reported field | Printed | Calculated from displayed inputs |
| --- | ---: | ---: |
| arXiv v1 Table 1, QRKD-Q teacher–student gap | 8.90 percentage points | 8.92 percentage points |
| arXiv v1 Table 1, QRKD-Q distillation gain | −5.11 percentage points | −5.13 percentage points |
| Indexed revision Table 2, full QRKD distillation gain | +0.01 percentage points | −0.01 percentage points |
| Indexed revision Table 3, QRKD-Q normalized distillation gain | 0.0866 | 0.0860 |

## Circuit implication

ArXiv v1 Eq. 15 gives one block (`r=1`) of local Ry rotations followed by an open chain of CNOTs. Indexed OpenReview Eq. 8 repeats the entire block. Its experiments state `r=2` for fidelity and `r=1` for projection. The count `r` is the number of full blocks and is separate from the number of rotations inside each block. For full-state fidelity, applying the same final CNOT chain to both states preserves their overlap. At `r=1`, cancelling that chain leaves a product of single-qubit overlaps. At `r=2`, a chain remains between rotation blocks and can change the overlap. The starter numerical example demonstrates that difference. This is a statement about the written full-state fidelity maps. Learning performance and actual author implementation remain unverified. [Circuit source map](../../research/specifications/source_audit/SRC-001-S1.md#equations-and-experimental-settings) · [Starter numerical checks](../milestones/00_LAUNCH.md#evidence-at-startup)

## Source boundaries and next checks

The arXiv v1 PDF and HTML are retained with byte hashes. The revised findings come from the indexed primary text of the named OpenReview PDF. Direct PDF and edit-history access returned HTTP 403, so exact revision bytes and date remain unresolved. The PMLR page establishes the proceedings citation, and its linked PDF returned HTTP 404. The independently written MerLin project is pinned at `f61fb9a3839f219aaee3ec7b63dad9176b5fcfd0` and covers vision using its own kernels. [Source map and locators](../../research/specifications/source_audit/SRC-001-S1.md) · [Retention manifest](../../research/evidence/retained/SRC-001-S1-20261121.json)

Acceptance satisfied the dependency for five tasks. `SRC-002` can execute focused student-gradient checks on the pinned third-party paths. `SPEC-001` and `SPEC-002` can test teacher–student feature correspondence and valid-token perplexity. `TN-001` and `TN-002` can derive and independently check which simplifications apply under each repetition count. The source audit measured no training, physical-device performance, or hardware forecast. [Task catalogue](../../research/tasks.json)

## Reproduce

From the canonical checkout, with Python 3.11.5 and beautifulsoup4 4.12.2, replay the comparison on the retained run `SRC-001-S1-20261121`. The recorded CPU shell wall time was 0.97 seconds. Campaign-wide token usage remains unknown.

```powershell
& 'C:\ProgramData\Anaconda3\python.exe' -X utf8 research/sources/SRC-001/compare.py artifacts/SRC-001-S1-20261121
```

Comparison code was run originally at `7557a236d6ea32b14531cdb7159db4b49cd53ad5`. The canonical stored comparison and indexed table extract have SHA-256 values `69834f70169b4979e8586d1220385787629f85ad3723c29d14e4f15d703be4b2` and `3770d8c4e759c490b1a0a1965f9d9e54b5665ec9d32368f5499e3bd622e058f5`. [Protocol](../../research/protocols/SRC-001-S1.md) · [Task review](../../workstreams/reviewer/reviews/SRC-001_S1.json)
