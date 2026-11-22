# Row-L2 R1 supplied a positive fitting loss on every pilot update

Across the eight fresh W2-SMALL-R1-P8 treatment seeds, the native mean Huber loss was positive on all **1,016 applied updates**, 127 of 127 for every seed. There were zero structurally empty graphs and zero observed exact-zero losses on nonempty graphs. The fits used 263,808 owned targets and 4,056 ordered pair occurrences, or 3,040 distinct undirected pairs summed within steps. All 4,056 occurrences belonged to positive-Huber steps. The journal stores the stepwise Huber mean, so positivity of every individual edge is undetermined. The 1,016 physical precharges all applied, with zero AMP skips or retried targets.

The coefficient-weighted R1 term had a pooled median of **1.9071×10⁻⁶** and a range of **2.8973×10⁻⁹ to 4.0681×10⁻³**. As a fraction of the same-step ordinary CE+KD objective, its median was **2.5012×10⁻⁷** and its range was **4.0315×10⁻¹⁰ to 4.9774×10⁻⁴**. The latter maximum is about 0.0498% of the base on its step. The raw Huber median was 7.6284×10⁻⁵, with range 1.1589×10⁻⁷ to 0.16272. Recombining the two terms recovered the logged objective to within 7.226×10⁻⁷, below the native 3×10⁻⁶ tolerance. [Frozen method](PROTOCOL.md)

| Applied steps | Observations | Weighted auxiliary median | Ratio to CE+KD median | CE+KD median |
| --- | ---: | ---: | ---: | ---: |
| 1–42 | 336 | 1.7393×10⁻⁶ | 2.0172×10⁻⁷ | 8.4559 |
| 43–85 | 344 | 1.6358×10⁻⁶ | 2.0536×10⁻⁷ | 7.6950 |
| 86–127 | 336 | 2.6825×10⁻⁶ | 3.7430×10⁻⁷ | 6.8097 |
| 1–127 | 1,016 | 1.9071×10⁻⁶ | 2.5012×10⁻⁷ | 7.6177 |

Each statistic weights every applied step equally. The larger pooled last-window median weighted loss was present in six of eight seeds when compared with the first window. These are pre-update fitting values at different successive states and batches. The shared tape and eight initializations delimit the description.

| Pilot seed | Weighted auxiliary median [min, max] | Ratio to CE+KD median [min, max] |
| --- | ---: | ---: |
| 1109163036 | 2.0974e−6 [2.8973e−9, 4.0382e−3] | 2.7760e−7 [4.3627e−10, 4.9152e−4] |
| 1459189960 | 2.2324e−6 [2.9558e−9, 4.0251e−3] | 2.9361e−7 [4.0315e−10, 4.9021e−4] |
| 727107642 | 2.1341e−6 [2.9542e−8, 3.9504e−3] | 3.0272e−7 [4.7533e−9, 4.8387e−4] |
| 316038080 | 1.6215e−6 [8.0491e−9, 4.0674e−3] | 1.9954e−7 [1.0786e−9, 4.9584e−4] |
| 2099614974 | 1.6613e−6 [1.0439e−8, 4.0372e−3] | 1.9892e−7 [1.5733e−9, 4.9110e−4] |
| 1804123049 | 2.0343e−6 [1.6121e−8, 4.0368e−3] | 2.6078e−7 [2.3142e−9, 4.9166e−4] |
| 1033900495 | 1.3536e−6 [1.3985e−8, 4.0681e−3] | 1.8522e−7 [1.7852e−9, 4.9774e−4] |
| 952968632 | 1.8679e−6 [2.8439e−8, 4.0038e−3] | 2.1361e−7 [3.5305e−9, 4.8871e−4] |

The exact base is .5 CE plus .5 T² teacher-to-student KL at T=2, divided by B4 owned targets. The auxiliary loss is averaged over first-B1 pair occurrences and multiplied by .025. Its recorded magnitude confirms that the configured term was evaluated and positive. The journals contain no full-model gradient norms, directions or parameter displacements. The optimizer callback and scaler records establish application, and the objective ratio measures scalar loss. Development effects were outside this reduction.

CPU8 native PID 24932 ran the preserved source in 0.797 seconds elapsed with 0.125 process-tree CPU seconds and read 3,630,804 bytes. The process overlapped the separate confirmation job on CPU4 for 0.797 seconds. It opened no weight file, checkpoint or scores. All eight source trace hashes, initialization hashes and fit counts were reconciled against the original score-free status `d5f82c83276f15fa01068d7badaf5cabc7bcc263b27185cac14d87a089541c9b`. Raw fit journals remain in local workstation custody. [Reducer and replay](README.md)

The compact results and operational proof are preserved at `9532a2847262ca20f241d25ab53e401bc712c7bb:handoff/language-small-effect-v1/peer/fit-signal/`. The aggregate `fit-only.json` SHA-256 is `392296e693b4644e24178ddd2db8a6b2727036b665690bf8126e806d550e3c77`, and `PROCESS.json` is `f216cb3a678631e85f35acb1143477510bf6afc173d147b2504be124fe3113cd`. The independent source replay over a historical journal reconciled 48 summary values before this fitting return. [Independent source review anchor](#independent-review-anchor)

## Independent review anchor

The source receipt is `62739af0a955b34e24ef48ecbedd9d417ab150ec:workstreams/quantum_extensions/language_small_effect_fit_review/`. Its independent rational-arithmetic reduction agreed within 2.17×10⁻¹⁹ across 48 historical summary statistics. The real compact was transmitted without raw journal values, preserving the original custody boundary.

The independent field review at 434b373f5cbb2c4c8b1caa6e7588872833ad215e, workstreams/quantum_extensions/language_small_effect_fit_review/TERMINAL.md, matches all eight actual trace and initialization hashes, count and marginal checks, and the reported pooled medians.
