# TN-001. Encoding summary and kernel identities

## Written family

Let d=nL with n,L≥1, h∈ℝᵈ and qubits numbered q=0,…,n−1. Within a local block, chronological layer ℓ applies Ry(h[ℓn+q]) on each wire q. Define Ry(a)=exp(−iaY/2) and A[q,j]=1 if j mod n=q and 0 otherwise. With a=Ah, let R(a)=⊗q Ry(aq). E applies CNOT(0→1), CNOT(1→2), …, CNOT(n−2→n−1) chronologically. Multiplication acts right to left. From |0ⁿ⟩ the output is (E R(a))ʳ|0ⁿ⟩. Each repetition reuses h. The tensor index order is immaterial to the proof if used consistently.

S01-arxiv2508.13054v1 Eq. 15 and Fig. 3 motivate the zero-based indexing above for the one-block map. The literal one-based printed index skips the first layer. For S02-index-bc5f6bd8 Eq. 8 we adopt the same indexing and chronological staircase as an explicit interpretation inherited from S01. S02 gives r=2 for fidelity and r=1 for projection. The first-wire trace product is representative in both versions. The accepted source map identifies the accessible source bytes and limits of figure and implementation provenance. [Source map](../../../research/specifications/source_audit/SRC-001-S1.md)

## B01. Sufficient data and degeneracies

Same-wire generators commute and exponentiate additively. Different-wire gates commute by their tensor supports. Every local block therefore equals R(Ah) exactly. If Aδ=0 then replacing h by h+δ leaves the unitary of each repetition unchanged, for any fixed sequence of inter-block entanglers. The rows of A have disjoint nonempty support and AAᵀ=LI, so rank A=n and dim ker A=d−n. A basis consists of e[ℓn+q]−e[q] for 1≤ℓ<L and 0≤q<n. Any differentiable scalar statistic f(h)=g(Ah) has ∇h f=Aᵀ∇a g. Every coordinate on a wire receives the same partial derivative.

More generally, Aδ=2πk, k∈ℤⁿ, multiplies R by (−1) to the power Σq kq. The repeated state acquires phase (−1) to the power rΣq kq. All pure-state density matrices and both kernels are invariant. Each wire sum modulo 2π is a sufficient feature summary for both editions. It characterizes the one-block pure state up to phase, since equality of product projectors implies equality of each one-wire projector, whose Bloch vector is (sin aq,0,cos aq). For other readouts or repeated maps sufficiency permits further degeneracy. For instance, with one wire and r=2, changing a by π already gives the same ray. Basis changes, learned preprocessing or an intervening noncommuting gate require their own grouping proof. With a fixed Z between two Ry angles on one wire, input (π/2,−π/2) and (0,0) have equal sums and produce orthogonal states.

## B02. Common suffix and global fidelity

For arbitrary normalized pre-suffix states u and v, (Wu)†(Wv)=u†W†Wv=u†v whenever the same unitary W is last on both states. The identity applies to the complex overlap and to its squared modulus. A common unitary earlier in the circuit generally has input-dependent operations on its right in the bra–ket contraction. In particular, with a single block the final E cancels. Each remaining inner product is ⟨0|Ry(bq−aq)|0⟩=cos((bq−aq)/2), so K₁(a,b)=Πq cos²((bq−aq)/2). Its derivative in aq is −½sin(aq−bq) times the product excluding q. The expression remains defined at a zero factor. Amplitude overlap can change sign under 2π shifts even when its square is unchanged.

For r=2, removing the final E leaves the overlap ⟨0|R(a)† E† R(a)†R(b) E R(b)|0⟩. E† and E are separated by R(b−a). For n=2 take a=(0,0) and b=(π/2,0). In chronological wire order (q0,q1), the first CNOT maps |+0⟩ to (|00⟩+|11⟩)/√2. After the second local rotation the |00⟩ amplitude is 1/2 and the full fidelity is 1/4. K₁ gives 1/2. Dropping the internal CNOT and combining the rotations gives zero. With a suffix that differs between endpoints even a one-block overlap can change, since Wa†Wb need not be the identity.

Across operation orders the final common suffix always cancels. With fixed E fixing |0ⁿ⟩, changing the entire repeated word from (ER)ʳ to (RE)ʳ merely moves one E from a common suffix to an inactive common initial gate. These two words thus yield the same global fidelity for any r. Reversing the order of gates *within* E is a different change, which can affect the two-block interior. These distinctions matter when interpreting an order-insensitive fidelity check.

## Representative first-wire projection

Define P=Tr(ρ₀(a)ρ₀(b)), ρ₀=Tr₁…ₙ₋₁ |ψ⟩⟨ψ|. A common suffix that factorizes across the measured/environment cut, W=W₀⊗Wenv, sends ρ₀ to W₀ρ₀W₀†. Trace cyclicity then preserves P. This is a sufficient class. A CNOT across that cut can change P even on the diagonal. With n=2 and a=(π/2,0), the first-wire purity is 1 before CNOT and 1/2 after it. Unitary gates acting only on discarded wires after the crossing disappear under the partial trace.

For the stated ascending staircase and r=1, just the first CNOT touches q0. The q0 computational-basis diagonal has entries cos²(a0/2) and sin²(a0/2). The off-diagonal is ½ sin(a0)⟨Ry(a1)0|X|Ry(a1)0⟩=½ sin(a0) sin(a1). Hence the representative statistic for n≥2 is

P(a,b) = [1 + cos(a0)cos(b0) + sin(a0)sin(b0)sin(a1)sin(b1)]/2.

Only cos(a0) and sin(a0)sin(a1) per input are needed. Changing any sum on wire q≥2 is invisible to this projection. At n=1 the first wire is the entire state, giving K₁. These conclusions assume the written projection, chronological staircase and one repetition. The authors' actual experimental projection is unresolved.
