# Analytic formulas and measured work

Let the grouped angles on row a be h_a and define the real one-wire amplitudes v_a(0)=cos(h_a/2), v_a(1)=sin(h_a/2). Group indices are interleaved as in TN-001. For r=1 the shared terminal staircase cancels from a global fidelity, so its value is the product of cos²((h_a−h_b)/2). The two-block variant can retain only the interior staircase when forming the overlap.

For each physical wire q let the previous bra and ket prefix parities be u and v, and their new prefix parities i and j. The first staircase maps the computational bits to these prefix parities. Thus the prior local input bits are i XOR u and j XOR v. The second local rotations enter the overlap as Ry(h_b−h_a). Define the four-by-four transfer entry

T_q[(u,v),(i,j)] = v_a(i XOR u) v_b(j XOR v) Ry(h_b−h_a)[i,j].

The amplitude equals e₀₀ᵀ T₀ T₁ … Tₙ₋₁ 1, where the initial prefix is zero on both branches and 1 sums over all terminal parities. Square this real amplitude to obtain the kernel. Pair order and repeated endpoint gradients are handled by Torch gathers. The batched product evaluates adjacent matrices in a balanced binary tree without changing their chronological order. For P pairs its arithmetic work and saved array sizes are O(Pn) at fixed parity dimension, with O(log n) serial batched multiplication stages. This implementation materializes 16Pn initial transfer entries. A sequential scalar recurrence needs only four active weights for one directional derivative. The latter provides an independent comparator for that derivative, whose output is smaller than the full feature VJP measured here. [Independent scalar recurrence](../../../src/qrkd/path_transfer.py)

For the representative r=1 first-wire projection, TN-001 gives [1+cos(A)cos(B)+sin(A)sin(B)sin(u)sin(v)]/2, where A,B are first-wire sums and u,v second-wire sums. An equivalent nonnegative evaluation uses C₊=cos²((A−B)/2), C₋=cos²((A+B)/2) and

K = [s₊ C₊ + s₋ C₋]/4, where s₊=(sin u+sin v)²+cos²u+cos²v and s₋=(sin u−sin v)²+cos²u+cos²v.

Indeed s₊=2(1+sin u sin v), s₋=2(1−sin u sin v), C₊+C₋=1+cos A cos B, and C₊−C₋=sin A sin B. This positive-sum form avoids explicit subtraction of nearly equal terms in the trace product. For just one wire the projection equals full fidelity. The public checked implementation groups the complete supplied raw bank. Aligned features already resident in memory, including validation and grouping, are part of its measured work. The formula itself uses only the first two wire sums.

Dense REF-001 stores O(U 2ⁿ) final amplitudes for U active rows and differentiates all of its statevector operations. At n=10 and U=6, one float64 state batch occupies 49,152 bytes; temporaries, gathers and the gradient tape add storage. The same single batch would reach 768 MiB at n=24. The dense API limit of ten wires governs admission. The MPS default strips the common final staircase for fidelity, retains it for projection, and stores O(Unχ²) site entries for maximal branch bond χ. At fixed r, χ is bounded independently of width. The three algorithms return the same scalar observable on every shared comparison. These asymptotic statements follow from their data structures. Timings describe the registered finite input regime. [MPS construction](../tn003/algorithm.md) · [Accuracy and timing protocol](../../../research/protocols/TN-004-v1.json)
