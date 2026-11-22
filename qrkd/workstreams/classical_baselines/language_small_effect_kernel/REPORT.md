# The small-effect route reuses the exact prior row-L2 R1 objective

The source binder loads the same row-L2 objective and native route used in the signed RTX 4070 run. It verifies the underlying comparative training loop, ownership logic, feature pooling and baselines by source hashes and import identity. Its wrapped evaluator is the native evaluator object. Only first-B1 semantic loss is intercepted. On a four-window synthetic actor, the historical wrapper and bound wrapper returned identical receipts and bit-identical student gradients across all 158,976 coordinates. The ordinary branch had bit-identical CE and KD sums. The toy optimizer observer performed no parameter updates. [Exact transport binder](exact_route.py) · [Audit records](result.json)

The historical trained objective uses 32 contiguous bin means at widths 384 and 768, row normalization by max(L2, 1e−12), unit scale, and cyclic four-wire sums. After the identical CNOT staircase cancels in the overlap, the exact global fidelity is \(\prod_{q=0}^3\cos^2[(\theta_{i,q}-\theta_{j,q})/2]\). The matched first-B1 occurrence sequence is 01,12,01,23. Repeats retain their weights. The teacher is detached. Native mean δ=1 Huber receives coefficient .025 once. The ordinary base contribution is \([.5\sum CE + .5\sum T^2\,\mathrm{KL}(p_{teacher,T}\Vert p_{student,T})]/N\) with T=2 and N the complete B4 owned count. CE and KD cover the same causal full-vocabulary targets across all four physical rows.

| Verified observation | Result |
| --- | ---: |
| Historical fit step 1 owned targets | 319 |
| Historical fit step 1 raw Huber | 0.06217493861913681 |
| Historical fit step 1 objective reconstruction error | 1.67e−9 |
| Synthetic exact actor versus untiled full-vocabulary plus dense oracle, relative parameter-gradient error | 1.252e−7 |
| Six retained fitting windows, exact row-L2 FP32 value error versus explicit dense states | 1.687e−7 |
| Exact row-L2 FP32 weighted raw-hidden VJP error across retained fitting windows | 4.332e−11 |
| Exact row-L2 FP64 value / weighted raw-hidden VJP error | 5.552e−16 / 1.356e−19 |

The historical RTX 4070 transformer and vocabulary path ran with native FP16 CUDA autocast and scaler 65,536 at step 1. The historical same-state fitting prepass recorded both final hidden tensors as FP32 in each B1. The row-L2 kernel arithmetic disabled autocast. The first applied fitting loss and the independent same-anchor calibration recorded identical raw Huber on the same positions. The local toy checks use CPU FP32. Source equivalence and successful oracle checks do not imply bit-identical results across hardware, seeds or model states.

## The optional matched Gaussian is a distinct kernel and gradient

The separately exported foil is \(G(d)=\exp(-\lVert d\rVert^2/4)\) on the exact four post-normalization wire differences. It preserves the same paired roles and mean Huber, with .025 applied by a future native caller. There is no bandwidth search. This uses the row-L2 encoder, which differs from the previous width-normalized Gaussian probe. The same mathematical \(d\) enters the exact fidelity. On \(|d_q|<\pi\), each log fidelity term is \(-d_q^2/4-d_q^4/96+O(d_q^6)\), yielding a leading quartic value gap and cubic derivative gap. Row normalization bounds the full four-wire difference norm by \(2\sqrt{8}\) because the wire-group rows are disjoint and each has length eight. This bound does not ensure the small-angle regime. [Conditional callable](conditional_gaussian.py)

On the six older fitting windows, the largest Gaussian-minus-R1 score gap was 0.03785 on the student and 0.00666 on the teacher. Only 6 of 24 student and 22 of 24 teacher ordered pairs were within the descriptive 0.5-radian coordinate range. The largest observed coordinates were 1.672 and 0.932 radians. Neither role crossed π. Weighted raw-hidden gradient cosines ranged from .99527 to .99996, with relative differences of 4.41–17.43%. The separate signed raw score-gradient relative differences ranged from 2.47–12.83%. High directional agreement leaves meaningful magnitude differences, and these are fitting feature derivatives at selected archived states. They give no assurance about fresh full-model gradients or student quality. The foil stays outside the pilot. The prospective registration requires independent confirmation with a two-sided 95% interval upper bound below zero and a mean row-L2-minus-KD NLL of at most −0.0013292435495019404. If separately budgeted, the foil uses the first eight prespecified confirmatory seeds and reuses their paired controls. The registration is pinned at e867ee19ceec008059b6c49e29cc1ef7008012e5, handoff/language-small-effect-v1/REGISTRATION.json.

The first local audit invocation collided with two archived modules named probe. It was corrected by reusing the independently authenticated fit-cache loader. The signed actor and method did not change. The successful audit opened no model checkpoints, used no CUDA, made no optimizer update and read no new pilot labels or scores. The result SHA-256 is fdcc07cb911c24aa3e03d6e3e9acc58efa2a7822e882c1adaf3512d492d39157. [Runnable audit](audit.py)

~~~powershell
python -s -B -X utf8 workstreams/classical_baselines/language_small_effect_kernel/audit.py --output <fresh-result.json>
~~~
