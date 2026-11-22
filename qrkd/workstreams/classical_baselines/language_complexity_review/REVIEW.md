# Independent review of COMPLEX-LM-01

Review of 71c70757cc749b139975396fe5a2208935d13f9d. The fixed-depth fidelity algorithms, occurrence derivatives, shot arithmetic and conditional whole-step accounting pass. The native M1 hidden map and its raw-coordinate gradient bound require a correction before attributing those formulas to the measured WikiText-2 relation. The correction leaves the fixed-depth arithmetic orders unchanged. [Independent outputs](checks.json)

## Material correction to native M1

The producer's direct raw-coordinate cyclic grouping defines a related mathematical family. In M1, token_features first computes B=32 consecutive means of b=h/B raw coordinates. The native preparation divides by √B and the encoded kernel sums every fourth normalized bin. For four wires and role-specific scale s, the exact angle of wire q is

~~~text
a_q = s/(b sqrt(32)) × sum[k=0..7, i=0..b−1] x[(4k+q)b+i].
~~~

This changes both placement and coefficient in the scalar formula, coefficient in the raw pullback, and coefficient in the probability-alert-to-raw-gradient bound. The synthetic impulse pair x=e₀, y=e₁ is in the same native bin and has fidelity 1. Treating its raw coordinates as cyclic wire inputs gives 0.998698623 at h=384 and 0.999349135 at h=768. The native eager implementation first computes bin means from each used row. It gathers and subtracts 32-bin row pairs. Its visible work therefore has an input grouping term and a 32-bin per-pair term. A general bin-based family requires n divides B and B divides h. The 4,608 raw values and 32 final angles counted for a representative four-anchor batch remain correct.

Let c be a raw coordinate and let q=floor(c/b) mod n. The corresponding student gradient component is s/(b√B) times the angle derivative on wire q. For an incidence multiplicity r_i and p original pair occurrences, the raw error bound is |λs| r_i d η (C+L_φ)/(p b√B) for the native bin grouping. Keep p as the mean denominator even if an exact stationary self-pair is supplied without a physical setting. Numerical cancellation in the native cosine product can have a different reduction order from its regrouped equivalent.

## Circuit, gradients and access model

Independent Kronecker-layer and explicit prefix-XOR constructions matched the transfer formula at eight width/depth cases through six wires and four blocks, including unequal layer angles. Maximum value error was 9.72×10⁻¹⁷. Complex differentiation of both endpoint tapes agreed with the separate occurrence-shift sums and transfer derivatives to 3.34×10⁻¹⁶. With d=2 and one wire, shifting every tied occurrence together by ±π/2 gives a derivative near zero for the witness, while the correct tied derivative is −0.881957807. The unshifted common final staircase cancels for a global fidelity. In the independent GHZ fixture, discarding it changes the first-wire self Hilbert–Schmidt statistic from 0.5 to 1.0. Full branch cut ranks of two in that fixture coexist with a simple product fidelity.

An ascending nearest-neighbor CNOT ladder has exactly one operator-Schmidt-rank-two gate crossing each contiguous open-chain cut per block. The Schmidt-rank upper bound is 2^min(d,k,n−k), or d−1 in that expression after the global suffix cancellation. The direct all-depth boundary labels have two branch parities per interior layer and dimension 4^(d−1). Forming a transition table can use quadratic local scratch in that dimension. A streamed contraction can recompute entries while keeping forward/reverse messages of length proportional to the boundary dimension. For fixed depth, and for depth at most logarithmic in width with the stated arithmetic model, these are polynomial upper bounds. They establish neither a scalar rank-derived time lower bound nor hardness for other geometries and observables.

With the native bin rule and immutable role keys, an independent raw Huber VJP check matched complex differentiation to 7.20×10⁻²¹ at R1 and 6.57×10⁻²¹ at R2. It used the original four ordered occurrences including the duplicate. Discarding that duplicate while changing the mean denominator changed both witnessed scalar losses. Student angle shifts must be summed over occurrences and multiplied by the retained loss incidence weights. Teacher values are fixed targets.

A serial exact explicit-coordinate read lower bound is scoped to nondegenerate dense raw inputs with a witness on which each unread coordinate can perturb the answer. Explicit result or adjoint materialization has the output-write lower bound in its declared shape. Cached angle rows, zero-incidence coordinates, implicit raw adjoints, and a single aggregated output can change the applicable bound. Replacing a volume of coordinates by n precomputed angles changes the input interface.

## Precision, shot schedules and complete model steps

The value and gradient formulas are exact over reals. Fixed scalar cost leaves an arithmetic bound. Target precision additionally requires rounding-objective assumptions, adequate exponent range, and elementary-function evaluation at the required bit cost. For R2, bounding each four-state matrix by a norm of at most four gives conservative exponential worst-case amplification in path length, and a sufficient fraction-bit bound linear in path length plus the requested absolute-precision logarithm. This is a sufficient bound. A relative guarantee needs a nonzero fidelity floor and control of near cancellation. The maximum work or precision bound cannot be read as a lower bound.

The 30 and 102 logical settings for the representative R1 and R2 schedules produce the stated sufficient independent Bernoulli shot budgets. At per-setting absolute error .01 and family failure .05 I independently obtain 1,063,530 and 4,240,140 total shots. The union bound uses calibrated sampling and does not establish a task-resolving gradient tolerance. Near-half Bernoulli two-point testing yields a worst-case lower bound only for direct independent samples under the stated oracle. Analytic evaluation, coherent access, routing, compiled schedules, parameter upload, readout transport, and systematic error require their own accounting.

The signed RTX 4070 Laptop measurement b37aacd covers ten full timed optimizer steps plus five warmups and separately timed student-only signed VJPs. On its 4-pair isolated panel the alternatives achieved speed ratios 2.124 and 1.536. At the full-step boundary the corresponding ratios were 0.987/0.934 and 1.038/0.980 across the two repeats. These data supply no measured in-step relation fraction and no consistent whole-step acceleration. Output-head work, teacher/student model execution, live student backward, optimizer, precision, transfers, and any shot preparation/readout stay in the comparison. The train runner uses four logical windows with context bounded by 128. Record actual per-row and per-step length or use the upper bound. Full-step parity in the signed GPU result covers scalar objective and one complete projection update.

## Replay

From this worker worktree, use the local project Python and Git objects for the signed evidence. The independent checks read no corpus, model, held-out record or accelerator.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& C:\Users\Ryaan\Desktop\qrkd\.venv\Scripts\python.exe -s -B -X utf8 workstreams/classical_baselines/language_complexity_review/check.py artifacts/complex-lm-independent-replay.json
~~~

The first replay used binary floating-point equality at the analytically unit-fidelity impulse. The second used a 10⁻¹⁴ absolute comparison and reproduced the witness.
