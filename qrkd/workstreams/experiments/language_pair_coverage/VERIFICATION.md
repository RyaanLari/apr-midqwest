# W2-COVER-R1 fit-only verification

The final frozen source at 44753f5b7dc8174482d3de4205a7d727192e0474 passed its native CPU rehearsal. It exercised the real registered first B4 and an outcome-free fixture cut from the same real fit windows at four, three, two and one owned target. The latter preserves the left context and activates the uneven denominator and zero-pair skip.

| Fit fixture | Ordered occurrences by physical B1 | Pooled raw Huber error | Complete objective error | Max full-parameter gradient error |
| --- | --- | ---: | ---: | ---: |
| Registered first B4 | 4, 4, 4, 4 | 4.89×10⁻¹¹ | 0 | 0 |
| Four shortened real-fit prefixes | 4, 3, 2, 0 | 1.68×10⁻¹¹ | 0 | 0 |

The numerical reference explicitly enumerates every pair Huber contribution, including duplicate occurrences, then divides its sum by the total occurrence count. The actual wrapper uses four native base-loss forwards, adding each row's own mean times its occurrence weight, and retains all 76 parameter gradients. Both fixture gradients have relative L2 error zero against this reference. A separate λ=0 call returns bitwise identical scalar receipts and zero gradient discrepancy against the native ordinary KD path. Student and teacher weights stayed unchanged. The direct CPU wrapper test used a read-only callback to observe gradients without applying AdamW updates.

The independent tensor review bound the same adapter bytes and ran a separate analytical R1 gradient oracle on a real B4. Its full-parameter maximum error was 8.31×10⁻⁸ and relative L2 difference was 4.69×10⁻⁷. It also found a covered-to-sparse fit-only norm ratio of 0.5315901 and gradient cosine 0.4848746 at λ=4 on the fixed first B4. Those magnitudes describe the intended support change at that state, with the scalar loss weight unchanged. Independent review and its input hashes are recorded at 08825b4e234668bffae222dcd12ce63ce75ad521.

The final producer fit-only check took 71.875 s on logical CPU 1. It performed zero optimizer updates, initialized no CUDA runtime, and did not read or score development. It binds the three exact source files and original public model and fit payload. The remote GPU and development endpoint await the separate approved gate and matched MiniLM terminal review.

- Producer CPU result SHA-256 f09b6f55dfbe5a929813c7ee5959204e3ded4f6fe1387da359bdfd5c863f135e. [Raw verification](../../../artifacts/w2-cover-r1-cpu-dry-r2/cpu-dry.json)
- Registered all-window study and original tape. [Exact replay and custody requirements](README.md)
