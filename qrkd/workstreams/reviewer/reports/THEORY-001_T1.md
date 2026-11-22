# Independent mathematical review of THEORY-001 and B05

I recommend accepting THEORY-001 and marking B05 supported for the scoped characterization below. The written inference from matched within-model relations to same-input predictions fails even on the entire finite population with an injective isometric encoding and a common 1-Lipschitz readout. Task and output supervision can constrain the discrepancy left by the relation loss.

## A separate exact counterexample

Take the three real unit vectors `(1,0)`, `(3/5,4/5)` and `(5/13,12/13)`. Encode each as a pure projector. For each indexed student sample, rotate its teacher vector by the same 90-degree rotation before taking the projector. Use the vectorized projector as the common hidden-space coordinate, with its usual Frobenius metric. The encoding is an isometry on these six distinct projectors. The encoding into a pure ray identifies each projector uniquely. Use population weights 1/7, 2/7 and 4/7, with all three points observed.

Both full fidelity matrices have off-diagonal entries 9/25, 25/169 and 3969/4225 in the same order. Each matched teacher–student pair is orthogonal, so all three cross fidelities vanish. The hidden-coordinate MSE is exactly 2. The shared linear measurement that returns the first diagonal entry is 1-Lipschitz for the Frobenius norm. Its output MSE is exactly 56052103/124954375. Thus even a nonconstant full Gram, an exact comparison metric and a shared readout leave a positive error at zero relation residual. The source's classical distance premise also holds here because conjugating projectors by a common orthogonal matrix preserves Frobenius distances. [Exact calculations](../checks/theory001_results.json)

## What follows and what needs assumptions

For two full Gram matrices that agree, send a teacher linear combination with coefficient vector `a` to the student combination with the same coefficients. Each squared norm equals `a* G a`; a zero representation on one side is also zero on the other. This defines a surjective linear isometry between sampled spans. For a Gram discrepancy `E`, the scalar difference for such combinations is bounded by `||E||op ||a||²`. Fidelity Grams use the real span of Hermitian projectors. Euclidean squared distances determine the centered Gram by double-centering. Both statements leave the coordinate system free.

For pure qubit projectors with Bloch vectors x, y and z, `tr(Px Py Pz)` has real part `(1+x·y+y·z+z·x)/4` and imaginary part `det(x,y,z)/4`. The checker uses three independent Bloch vectors and reflects their y coordinates. This preserves every pair dot product and hence every fidelity, while the cyclic trace changes from 2/5+i/5 to 2/5−i/5. A common physical unitary would preserve the trace. A second example fits two supervised edges of a connected three-vertex path exactly, while the full ordered relation residual has squared sum 2. These checks establish two further limits on interpretation.

A fixed, shared system of anchors with positive minimum singular value on the comparison subspace converts anchor residuals into coordinate error by the inverse singular-value bound. Direct cross-model pure-state fidelity controls shared measurement discrepancies through trace distance. A fixed shared kernel coefficient vector gives an empirical prediction difference bounded by the Gram operator discrepancy times its coefficient norm. Each statement requires the specified comparison or head.

The producer's empirical-to-population gap is independent of the isometry issue. In an additional scalar example, a teacher predicting zero and the 1-Lipschitz student `1−|x|` agree on both training points −1 and +1, while population mass 1/2 at zero gives MSE 1/2. A bound on observed coordinate error controls unseen behavior only with an additional coverage, regularity or statistical generalization assumption.

## Sources and reproducibility

I checked preserved S01 equation anchors `S2.E3–S2.E6` and `S3.E10–S3.E13`, and compared the version-aware producer source map for S02 §§2–3. The indexed S02 numbers for the quantum implication are 11–13. The revised PDF and edit date are unavailable in the frozen record. The producer's Huber-to-squared comparison on bounded residuals and the two-sided per-entry projection error bound are valid algebraic conversions. Neither supplies alignment or extrapolation. [Version locators](../../reproduction/theory001/SOURCE.md)

Run `python -B -X utf8 workstreams/reviewer/checks/theory001_exact.py` from the repository. Reviewer checker commit `c0743e821b9976320df780eb093b764b3350c42e` uses standard-library exact rationals. Producer `002ad0a8696bd8934e707be9020c145df14d7e3d` belongs to the distinct reproduction author. The conclusions track stated premises and the relation signal. No training-quality, frequency-of-collapse or hardware inference follows from this proof.
