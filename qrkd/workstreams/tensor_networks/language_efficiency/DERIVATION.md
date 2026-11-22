# Four-state contraction for two tied Ry/CNOT blocks

Let R(a) denote the product of local Ry rotations for one input. C is the ordered CNOT(0,1), CNOT(1,2), CNOT(2,3) staircase. A block applies R first and C second. Two tied blocks prepare C R(a) C R(a)|0⟩. In a global inner product the common final C cancels. The operator between the two first-block states then contains R(a)ᵀR(b)=R(b−a). The earlier C on each side remains.

The mapped bit at site q after the ascending staircase is the prefix XOR of original bits through q. At a cut, let (u,v) be the preceding bra and ket prefix parities and (x,y) the new parities. The original input bits are u⊕x and v⊕y. For a single rotation define f(a,0)=cos(a/2) and f(a,1)=sin(a/2). The transfer entry is

```text
Tq[(u,v),(x,y)] = f(aq, u⊕x) × f(bq, v⊕y) × Ry(bq−aq)[x,y].
A = [1,0,0,0] T0 T1 T2 T3 [1,1,1,1]ᵀ.
K = A².
```

This derivation keeps four bra/ket parity cases at each cut. The batched Torch implementation forms all 4×4 matrices and multiplies adjacent matrices in pairs, preserving the wire order. For P ordered pairs and n wires it forms 16Pn entries before reduction. At P=n=4 this is 256 floating-point entries per role, 1,024 bytes in float32 or 2,048 bytes in float64 for that initial tensor. A streaming scalar implementation can propagate four amplitudes using constant working space. Torch training also stores its reverse-mode intermediates. The formula assumes the specified staircase, tied angles, two blocks, zero initial state and squared global overlap. Other gate orders and observables require their own analysis.

The independent reference builds the full 16×16 CNOT permutation one elementary gate at a time. It constructs the local rotation product by Kronecker multiplication, and applies C R to an explicit state vector for each block. Its derivative inserts the exact single-wire rotation derivative in every occurrence of the tied angle. Each pair derivative is 2A times both endpoint overlap derivatives, scattered to the full raw hidden bank. Multiplication by the bin-mean/angle Jacobian restores the factor 1/(12√32) for each relevant student coordinate. The Huber derivative clips the student-minus-teacher residual and averages all four occurrences. In the version checked, the two copies of edge (0,1) contribute twice. All source rows, offsets and scales are retained in the M1 fixture.

[Existing transfer implementation](../../../src/qrkd/analytic.py) · [Independent full-operator reference](measure.py) · [Accepted exact MPS comparison](../../../research/evidence/TN-003-M1.json) · [Earlier backend benchmark](../../../research/evidence/TN-004-B1.json)
