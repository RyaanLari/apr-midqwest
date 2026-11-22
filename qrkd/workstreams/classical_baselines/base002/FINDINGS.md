# BASE-002 D1 findings

- The complete MNIST fixed-dose and separate same-ceiling searches selected the same C01 and C02 settings. Selected ordinary KD exceeds dense R1 by 0.5127 accuracy points on the mean of two development seeds, with opposite seed changes. Selected first-wire HS exceeds trig R1 by 0.5615 points.
- The matching dense and trig R1 formulas produce identical development accuracy numerators across all twelve seed-setting pairs. Their parameter digests differ. The direct FP64 input-VJP check agrees to 2.50×10⁻¹⁶ on the representative MNIST training batch.
- The same-ceiling searches each use 1,800 seconds per group and complete the prescribed twelve jobs per group at measured cold cost 309–432 seconds. The realized per-seed costs fail P1's 1.05 strict-spend criterion.
- Corrected WikiText-2 calibration on the GTX 1650 applied a real four-row update. The first audited seed and slot produced 8.19998 nats/token for KD and 8.27966 for R1 at the same 127-update dose and 129,276 verified development owners. This slot compares each family's own first registered setting. Full language development selection remains pending.
- The descriptive vision and primary same-ceiling searches are available for independent review at their named scope. [MNIST report](../reports/BASE-002_D1_MNIST.md) · [Language first pair](../../../research/evidence/BASE-002_D1-W2-v2-first-pair.json)
