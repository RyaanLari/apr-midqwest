# Native teacher-bank field review

All 504 little-endian FP32 occurrences match the frozen recipient-to-donor mapping. Each of the 126 original and displaced target vectors differs bitwise. Among the individual values, 249 decreased, 255 increased, and none stayed equal. The largest absolute difference was 0.988988 and the RMS difference was 0.246161. Every whole-vector and per-slot multiset is identical, with net signed change zero. The duplicate 01 slots agree bitwise in both streams. Step 164 received the empty vector.

At fixed recipient student scores, the change in the exact three-unique-score Huber adjoint is (2(t01−d01), t12−d12, t23−d23) for aligned t and displaced d. This follows from four times mean Huber in its quadratic domain. The Euclidean magnitude across these three coordinates ranged from 0.036010 to 2.091894, with median 0.328347. This quantity is observable from the teacher bank alone. Translation to a parameter-gradient difference requires the recipient's student Jacobian.

| Historical fit anchor | Native donor | Aligned relation/base gradient norm | Broken relation/base gradient norm | Cosine of the two relation gradients |
| --- | --- | ---: | ---: | ---: |
| 128 | 184 | 0.11882 | 0.03072 | 0.99764 |
| 129 | 240 | 0.00748 | 0.15305 | 0.91686 |
| 130 | 210 | 0.10105 | 0.00795 | 0.93104 |
| 131 | 230 | 0.02425 | 0.00985 | 0.55994 |

The table contracts the actual GPU teacher targets with four archived CPU student score Jacobians and ordinary gradients, all measured at the same frozen step-127 checkpoint. Parameter-gradient strength falls at three anchors and rises at one. The native signed scalar-coordinate residuals depend on the student scores. At those four fixed CPU student states, no unique coefficient changed sign; the reweighting alone changed gradient direction and strength. This is a mixed-device, pre-update diagnostic. The actual evolving GPU parameter-gradient ratios cannot be derived from the target-bank receipt.

The same-graph GPU witness at step 128 compared the original intact objective to injecting its own detached targets. Its scalar, signed hidden VJP and weighted full student VJP errors were exactly zero on 30,339,456 active coordinates. The diagnostic used one teacher and one student forward, took 0.243 s, and reported unchanged student/optimizer, scaler and CPU/CUDA RNG with zero updates. The signed code forks the RNG during teacher capture, verifies both generator hashes and teacher tensor digest afterward, then checks the exact original warm checkpoint restore before this witness. The first precharge occurred after all four native receipt files were sealed.

The prepass used 126 native teacher forwards for 16,128 input-token presentations and 8,151 owned positions. It took 2.182 synchronized seconds. Torch allocated memory peaked at 308,079,104 B, or 40,181,248 B above baseline. Reserved memory peaked at 318,767,104 B, or 37,748,736 B above baseline. The actual native FP16 teacher/autocast returned FP32 final hidden tensors in all 126 captures. One 128×768 hidden output therefore occupied 393,216 bytes, correcting the prospective 196,608-byte FP16 buffer assumption in the map review. The relation targets occupy 2,016 payload bytes; the provenance-rich native bank JSON occupied 142,534 B.

The pre-endpoint bank origin, per-file lengths and SHA-256 digests, ordered plan, 127 factual capture hashes, and same-original-graph details are reproduced by `native.py`. It calls the already-frozen `field_check.py` and reads only the pre-endpoint target return and the prior fitting-only CPU Gram. The independent numerical output is `native.json`.

```powershell
C:\ProgramData\Anaconda3\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_warm_permutation_review/native.py
```
