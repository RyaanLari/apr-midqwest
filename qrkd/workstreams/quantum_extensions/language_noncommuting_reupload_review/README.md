# Exact classical review of the split-angle Ry–CNOT–Rz candidate

The split-angle circuit changed all 36 teacher and 36 student pair fidelities relative to its no-CNOT control at the registered absolute tolerance of 1e−10. It changed the raw student Huber gradient direction substantially. It failed both prospective predictive criteria on the six original fitting windows.

| Fitting measure | Value |
| --- | ---: |
| Mean teacher dissimilarity vs predictive JS Spearman, candidate | 0.657143 |
| Original global row-L2 R1 | 0.666667 |
| Identical two uploads with CNOTs removed | 0.657143 |
| Full-width teacher hidden cosine | 0.628571 |
| Candidate minus original, required ≥0.05 | −0.009524 |
| Strict candidate wins, required ≥4 of 6 | 2 of 6 |
| Median 1−cos between candidate and original weighted raw student gradients, required ≥0.10 | 0.592562 |

The CNOTs changed actual score magnitudes by up to 0.029623 for the teacher and 0.020005 for the student. Teacher distance ranks were identical to the no-CNOT ranks in each of the six windows. Candidate gradient norms were lower than original in all six. These observations concern the released fitting predictors and trained-teacher next-token distributions. Training utility, other student states and hardware performance were outside the measurement.

## Exact overlap and gradient

After the ascending staircase, the basis bit on wire i is the parity of input bits through i. Consecutive parities p,s determine the input bit p xor s. Define a two-state transfer matrix per wire. Its entry is the left and right real Ry input amplitudes for that input bit multiplied by exp(i(b_right−b_left)(s−1/2)). Initialize with [1,0], multiply in ascending wire order, and sum both final entries. Squaring the absolute amplitude gives the registered global fidelity. Relative phase zero makes the common staircase cancel. A single CNOT entangling a balanced control with a zero target gives a near-zero fidelity after a relative π Z rotation on the target. Omitting the CNOT gives unit fidelity in the same witness.

Prefix/suffix products place one differentiated matrix in the chain. The fidelity derivative is twice the real part of the conjugate overlap times its derivative. No division by an amplitude is necessary, including at its zeros. Split-angle gradients sum into the 32 normalized input bins. Above the epsilon threshold, subtract the component parallel to the normalized row and divide by the pooled norm. Below the threshold divide by epsilon. At equality the tested Torch clamp includes the norm derivative. Each adjacent block of raw coordinates receives the corresponding bin derivative divided by its block width. The native graph's repeated 01 contributes both cotangents to the same two rows.

For k distinct endpoints of width D, preprocessing costs O(kD). For p requested pairs of n wires the exact transfer costs O(pn) arithmetic after angle grouping. A forward pair uses two complex parity accumulators. An explicit derivative takes O(n) temporary storage per pair for intermediate products and O(n) time. Materializing raw input adjoints requires O(kD) output. The result covers this single ascending path and phase upload. On this four-wire CPU implementation the producer's explicit dense calculation had lower median forward and backward times. For one actual four-edge window the recorded median forward/backward times in milliseconds were 5.490/5.219 for transfer and 3.699/3.037 for dense. Across 24 batched edges they were 8.541/8.116 and 5.731/4.193, respectively. These are isolated relation measurements on one CPU and 61 repetitions, with separate forward and backward medians. [Producer timing and raw traces](../../classical_baselines/language_noncommuting_reupload/measurement/result.json)

## Reproducibility

The two parity accumulators and explicit pullback in `circuit.py` were checked against a separate little-endian gate-by-gate dense computation. Maximum candidate FP64 errors over all six fitting windows were 9.99e−16 for values, 1.49e−19 for weighted raw Huber VJPs and 1.47e−17 for signed raw VJPs. The maximum centered directional error was 8.02e−15. The FP32 dense calculation's maximum errors against the independent FP64 reference were 3.63e−7, 6.82e−11 and 4.67e−9, respectively. The teacher was detached. Thirty-two unit impulses, signed phase reversal, the one-wire case, no-CNOT factorization, self/duplicate edges and zero/epsilon normalization checks passed.

The independent implementation reproduced all three saved producer raw gradient arrays in all six windows, spanning 27,648 scalar coordinates. The maximum discrepancy was 1.04e−17. The arrays compare the signed candidate score VJP and both original and candidate weighted Huber gradients. SHA-256 checks bind the selected FP32 student and teacher rows, per-token occurrence identities and the archived teacher JS values. The primary result and cross-check are `field.json` and `producer-check.json`. The peer timing is reported from its separately metered run. Our review used one CPU2 thread, no model loads, optimizer work or new evaluations.

```powershell
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_noncommuting_reupload_review/verify.py
C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -B -s -X utf8 workstreams/quantum_extensions/language_noncommuting_reupload_review/peer.py 2980e6720342d14eeb9123b2f71860614ec7596c
```
