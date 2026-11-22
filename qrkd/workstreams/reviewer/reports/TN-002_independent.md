# Independent review of the exact physical-cut Schmidt bound

Fix any bipartition after wire k and write the state coefficients as a matrix M indexed by left and right bit strings. Local gates act as M ↦ A M Bᵀ and preserve rank when unitary. For the one CNOT crossing this cut, the next matrix is P₀M+P₁MXᵀ, using the control projectors on the left and target X on the right. Each summand has rank at most rank(M), hence the crossing at most doubles rank. Starting at rank one and counting at most r crossings gives 2ʳ. The matrix shape independently bounds rank by 2ᵏ and 2ⁿ⁻ᵏ. The result holds for every physical cut, including partial gate sequences. A shared final staircase cancels in a full overlap, yielding the same bound with r−1 for each shortened branch. This simplification concerns the full overlap and can change the representative projected measurement.

Successive Schmidt decompositions give an exact MPS with these cut ranks. With χ≤2ʳ, the usual two-local tensor storage is O(nχ²), and full dense SVD updates take O(nrχ³) fixed-precision arithmetic operations, plus O(d) feature preparation for shared raw angles. The exact rank result is independent of numerical truncation. Operation counts require separate control of input precision and implementation overhead.

To test sharpness independently, I built the entire integer transfer matrix using the inverse prefix-parity basis permutation and raw rotation numerators. For six wires, reducing each coefficient matrix modulo 103 gave rank lower bounds attaining the analytical upper bounds at all 35 tested cuts (full and shortened states at 1–3 repetitions and the product state at zero). Thus each of these ranks is certified over the rationals. For three repetitions, direct summation of all 40,320 signed determinant terms in the 8×8 center matrix agrees exactly with the producer's integer certificate. It is 81 modulo 103 and zero modulo 101. Choosing only the latter prime would have missed a nonzero determinant. [Independent code](../check_tn002.py) · [Exact results](../tn002_checks.json)

For a changed topology, a four-wire staircase fed by |++00⟩ produces basis labels (u,u⊕v,u⊕v,u⊕v). An added control from wire zero to wire three sends the last bit to v, so each side of the central cut receives four distinct bit strings in bijection. Its one-round Schmidt rank is four. Changing topology or letting r increase invalidates the fixed-depth, single-crossing conclusion.

I reviewed the independent four-wire rational witness and the producer's 192-cut small dense audit. The bound is a theorem for an ordered open path from a product input. It concerns the written QRKD map, subject to the revision's explicit staircase convention. The accepted implementation and fixed-r scaling required to close B03 remain pending. This review recommends accepting TN-002 only. [Producer proof](../../tensor_networks/tn002/proof.md)

Reviewer `01a20188-c71a-7c51-9938-ddccdca93cd0` froze independent code at `1fef3c3a1f3b10d96abdb6821d57e14e8601938e` and executed it on 2026-11-22 UTC against producer `273f515b7b19e23c8b9870f2338e5176452173c1` on a single CPU process using Python 3.11.5. There was no random selection, model training or QPU execution.

```powershell
C:/ProgramData/Anaconda3/python.exe -B -X utf8 workstreams/reviewer/check_tn002.py
```
