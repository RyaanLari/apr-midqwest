# How much token-pair separation reaches the four R1 wires?

Across six authenticated WikiText-2 fitting windows, **0.967% of the initial student's raw squared pair separation and 0.485% of the pretrained teacher's reached the four native wire directions**. The first operation, averaging consecutive coordinates into 32 bins, removed most of it. The subsequent exact R1 gate retained 98.20% and 81.68%, respectively, of the distance predicted from its *own* angles by a local quadratic approximation. These percentages have different denominators. They describe feature geometry on the enrolled windows. [Frozen measurements](geometry.json) · [Pre-observation protocol](PROTOCOL.md)

| Native ordered occurrences | Initial student, width 384 | Pretrained teacher, width 768 |
|---|---:|---:|
| Raw squared separation lost within the 32 bin means | 92.438% | 95.772% |
| Further raw squared separation lost by combining bins onto four wires | 6.595% | 3.744% |
| Raw squared separation in the four-wire subspace | **0.967%** | **0.485%** |
| Pairwise four-wire retention, minimum / median / maximum | 0.048 / 0.735 / 2.692% | 0.182 / 0.455 / 0.786% |
| Pooled exact gate distance / quadratic angle distance | 98.199% | 81.675% |
| Largest absolute single-wire angle difference | 0.459 rad | 1.270 rad |
| Four-wire retention after separately unit-normalizing the two endpoints | 0.967% | 0.431% |

The primary panel counts native edges 01, 12, 01, 23 in order, yielding 24 occurrences and 18 distinct edges over six windows. Each pooled percentage is a ratio of summed energies. The median gives each occurrence equal weight. Per-pair energies, exact fidelities, coordinate-normalized diagnostics, ranks and all numerators and denominators are available in the receipt. Every pair had nonzero raw and projected separation. [Pair-level data](geometry.json)

## Per-window results

A batch number is the zero-based position in the original seed-104729 fitting tape. S and T denote student and teacher. “Gate %” is the native exact kernel distance divided by the quadratic angle distance, pooled within that window. The final two columns compare raw cosine distance with R1 distance over the six unordered edges, using within-window Spearman ranks.

| Batch | Native four-wire %, S / T | Native gate %, S / T | All-six four-wire %, S / T | All-six ranks ρ, S | All-six ranks ρ, T |
|---:|---:|---:|---:|---:|---:|
| 10 | 2.028 / 0.376 | 97.37 / 97.45 | 1.299 / 0.395 | 0.143 | 0.771 |
| 34 | 1.029 / 0.469 | 98.33 / 85.03 | 0.738 / 0.437 | 1.000 | 0.886 |
| 52 | 0.578 / 0.500 | 98.12 / 95.67 | 0.768 / 0.524 | 0.029 | 0.771 |
| 73 | 0.780 / 0.549 | 99.15 / 79.35 | 0.608 / 0.558 | −0.543 | 0.886 |
| 94 | 0.835 / 0.470 | 98.78 / 75.43 | 0.783 / 0.499 | 0.029 | 0.600 |
| 115 | 0.584 / 0.200 | 98.81 / 99.12 | 0.607 / 0.237 | 0.257 | 0.943 |

For the primary repeated-edge panel, the student had 26 concordant and 4 discordant within-window order comparisons, and the teacher had 27 and 3. The repeated 01 produced six double ties per role, with zero other ties. On the all-six panel, the student had **51 concordant / 39 discordant** and the teacher **74 / 16**, with no ties. For example, the student in batch 73 ranked unordered edges 01, 02, 03, 12, 13, 23 as (4,6,5,1,3,2) by raw cosine distance and (4,2,1,3,6,5) by R1. Each set of six distances shares four endpoints. The rank correlations and counts are descriptive. The teacher's small retained energy coexists with comparatively stable ordering on these edges. [All rank vectors and tie counts](geometry.json)

## Mapping raw coordinates to angle and gate distance

Write the raw width as d=32b. Each bin averages b=12 student or b=24 teacher coordinates. Each wire sums eight interleaved bin means and divides by √32. Let A be this 4×d map, and let P be the orthogonal projector onto its four raw-coordinate directions. The rows of A have disjoint supports of d/4 coordinates each, with entry 1/(b√32). Consequently

\[
AA^\mathsf{T}=(8/d)I_4,\qquad
P=(d/8)A^\mathsf{T}A,\qquad
\|A\delta\|^2=8\,\frac{\|\delta\|^2}{d}
                 \frac{\|P\delta\|^2}{\|\delta\|^2}.
\]

Here δ is a within-window raw-coordinate difference. P replaces the coordinates on each wire's support by their common mean. The 32-bin and four-wire subspaces are nested, so the squared errors lost at those two steps add exactly. Measuring the raw projected share requires restoring the d/8 factor at each width. Pooling raw direction energy across teacher and student would mix different metrics and dimensions. The code independently reconstructs the same projector with four orthonormal indicator vectors. [Executable derivation and checks](measure.py)

For u=Aδ, the R1 distance is D=1−∏q cos²(uq/2). The local quadratic distance is ∥u∥²/4. Since 1−∏(1−xq)≤Σxq for xq∈[0,1] and sin²(t)≤t², the ratio Q=4D/∥u∥² is at most one. The observed pair-angle norms were 0.074–0.552 rad for the student and 0.153–1.763 rad for the teacher on the native panel. The gate's curvature mattered most on large teacher displacements. Across all six unordered pairs, pooled Q was 98.58% student and 81.17% teacher, while the corresponding four-wire raw energy shares were 0.790% and 0.488%. This decomposition measures the upstream loss of Euclidean separation independently of any same-angle approximation to the gate.

## Dependence on hidden-coordinate orientation

A common orthogonal change of basis applied to both endpoints within one model leaves raw Euclidean and cosine distances unchanged. The fixed wire map projects onto fixed coordinate groups, so the angle distance after a rotation O is proportional to ∥POδ∥². Teacher and student have distinct hidden widths and bases. Their within-role pair similarities meet in the scalar distillation loss. There is no cross-width raw-coordinate cosine in this experiment. Globally rescaling one model's coordinates leaves its raw projected *fraction* invariant and scales its angles. The gate distance can change under this scaling.

The coordinate-normalization sensitivity uses x/∥x∥ and y/∥y∥, for which squared Euclidean separation is exactly twice raw cosine distance. The observed raw row norms were 19.5898–19.5911 for the student and 60.0604–324.5675 for the teacher. On the native panel the constant-across-all-channels direction supplied 40.68% of the teacher's four-wire projected energy and 13.37% after endpoint normalization. For the student its raw share was 1.96×10⁻¹⁴. These shares are conditional on the small amount of energy that survived projection. An isotropic direction in d dimensions would retain 4/d (1.042% student, 0.521% teacher) in expectation. Restricting an isotropic direction to the zero-channel-mean hyperplane would instead give 3/(d−1), since one of the four wire directions is the constant vector. Neither isotropy assumption is an empirical null model for these six batches.

An exact witness uses x=e₀−e₁ and y=−x. Both changed coordinates fall in one bin so Aδ=0 and K=1, despite raw cosine distance 2. Swapping channels 1 and b moves one coordinate onto a different wire, preserving norms, means and raw cosine while changing K to cos⁴(1/(b√32)). This equals 0.99956605 at width 384 and 0.99989150 at width 768. The same effect persists for unit-normalized endpoints, with the rotation angle scaled by 1/√2. A mean-preserving Householder transform can rotate this centered unit contrast wholly into the centered wire subspace, changing the projected fraction from exactly zero to one. For a general difference with a nonzero mean, transformations preserving the constant vector retain the shared constant component. The raw linear nullspaces have dimensions 380 and 764. [Numeric witnesses](geometry.json)

## Mechanism and decision boundary

On these rows most raw separation disappears **before** the gate, even where the gate retains an appreciable nonlinearity. This identifies a concrete limitation of the fixed coordinate grouping. It does not identify which discarded directions matter for predicting text or improving a student. The 48 rows comprise four selected positions from one physical window in each of six pre-enrolled fitting batches, from one pretrained teacher and one initialized student. Other training states, windows and architectures remain unmeasured.

If the coverage study shows no benefit and the coordinator chooses a follow-up, one candidate motivated by this result is a **fit-only rank-four principal-component adapter**: select four orthonormal directions separately per role using within-window differences on a separately registered fitting bank, freeze them, and preserve the native role scale √(8/d), four-wire R1, pair support and ordinary-KD comparator. Disjoint fit windows can test whether more separation survives before spending a development evaluation. Capturing more raw energy alone would not establish a learning improvement. This report neither fits nor runs that candidate.

## Provenance and replay

Protocol `9e1a995` preceded calculation. The run read the immutable 113,518-byte NPZ at `a69940bce95e3c8dee7cd549c56710431d875689`, SHA-256 `2508b367a478009d7be0ff1302f01f5805b217e11bbe61116055fcfb849fa460`. It verified all member hashes, all 48 raw row hashes, offsets, role widths and original archive references, and reproduced the previously authenticated native angle differences and R1 scores at FP64 precision. The source token values and full original B4 archives were unnecessary for the computation. The analysis used one CPU6 thread, FP64 arithmetic on the archived FP32 coordinates, zero model forwards and zero scoring or fitting. The raw result SHA-256 is `b642b16c8afdb379b294111948d20cfb7e7310f10efadd7762abb615aea887a1`. Reproduce from this checkout using the command below. Only the run timestamp and execution-commit metadata vary across checkouts. [Source and output hashes](geometry.json)

~~~powershell
C:/ProgramData/Anaconda3/python.exe -s -B -X utf8 workstreams/tensor_networks/language_r1_geometry/measure.py $env:TEMP/w2-r1-fit-geometry.json
~~~
