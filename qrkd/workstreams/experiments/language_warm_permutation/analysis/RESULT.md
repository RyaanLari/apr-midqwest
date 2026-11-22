# W2-WARM-PERM-R1 measured return

The fixed permutation of teacher auxiliary targets increased development NLL by **0.004237692 nats per target** relative to intact sparse R1. It did not meet the registered −0.0100-nat threshold for substantial attenuation. The permuted arm had NLL 7.439291097 and PPL 1,701.5436 on the same 118,080 owned targets. Intact R1 had NLL 7.435053405 and PPL 1,694.3482, and ordinary KD had NLL 7.414048886 and PPL 1,659.1304.

| Permuted minus control | All 28 articles | Fixed 26 articles | Paired article 95% interval on 28 | Higher-loss articles |
|---|---:|---:|---:|---:|
| Intact sparse R1 at λ=4 | +0.004237692 | +0.004200609 | [0.002150659, 0.006039092] | 20 of 28 |
| Ordinary KD | +0.025242211 | +0.025212022 | [0.022719241, 0.027317891] | 28 of 28 |

All primary leave-one-out effects were positive, ranging from +0.003260579 to +0.004681540. The secondary leave-one-out range was +0.024371127 to +0.025601207. The interval uses 10,000 paired article resamples conditional on the one trained seed and reused public development cohort. The comparison identifies this fixed assignment at the same coefficient. The assignment can change the effective magnitude and direction of the auxiliary update.

The same seed-209837 warm KD donor, 76 Adam states, native scaler and CPU/CUDA RNG restore match both signed control receipts. The GPU captured 126 nonempty original first-window vectors. All 126 changed numerically under the fixed bijection, with 111 cross-article assignments. Both complete vector and per-occurrence marginals were preserved, with 504 FP32 scalars occupying 2,016 raw bytes. Step 164 kept its one predictor key, zero pairs and native base objective. The aligned-witness scalar, signed raw VJP and weighted full-parameter VJP agreed exactly on the 30,339,456 active coordinates in the restored first B1. The original target match was checked on every charged step. The live first whole B4's task CE and ordinary teacher KD sums match the intact run bit-for-bit.

All 127 of 127 physical attempts applied with zero AMP skips. The new arm used 32,779 causal targets and 504 ordered relation occurrences and reached global step 254. The maximum reconstructed optimizer objective discrepancy was 4.016e−7. The CPU-only verifier checked all 45 native files and the 28 exact scorer sidecars, with per-article target hash equality against both controls.

The RTX 4070 Laptop process exited successfully in 79.641 s of supervisor time and 76.906 s in the native ledger. The observer reported no competing numerical CPU workload. Teacher bank prepass took 2.182 s and the read-only identity witness 0.243 s. Summed synchronized fit was 44.109 s, with median 0.34364 s, and the scorer took 5.745 s. Peak fit allocated/reserved bytes were 1,075,388,416 and 1,224,736,768. The native checkpoint SHA-256 is `12df8f4a54df89faa75ec7815df99c4324d80f68b64cf4495edb463dad113832`. The binary remains on the peer and the local replay verified its sealed receipt.

The original and repeated full audit produced the same SHA-256 `df91e22f850e07ca47c862e9a156079cae370bcd0e5e190239775d196da5a004`. [Raw return bindings](EVIDENCE.json)

~~~powershell
& $py -s -B -X utf8 workstreams/experiments/language_warm_permutation/analysis/receive.py --archive $nativeZip --index $nativeIndex --zip-sha 4bcc8f8f08f332718faf3dd1656ffeeb6c98897001d032d634817326f2e1414d --index-sha 466f24363627e416f705e2c94a5782ee627b36f97ed5d18b3992b29ba38ffeb1 --output $freshAudit
~~~
