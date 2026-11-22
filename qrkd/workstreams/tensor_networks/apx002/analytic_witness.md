# Zero error in the kernel and discarded mass, opposite optimizer directions

Use four wires in the APX-002 f2 global-fidelity convention. Cancelling the common final ascending CNOT staircase leaves an ascending CNOT after the first local Ry layer and a second tied local Ry layer after it. Set both leading wires to angle zero. On the last two wires the source angles are (a,b) and the fixed partner angles are (t,π/2), with b=t=π/4. Differentiate only a, at a=0. Let v(x)=Ry(x)|0⟩.

For the source at a=0 all CNOTs act on product states, giving final |0⟩v(2b). The target stays a product because the last target wire is |+⟩ through its CNOT, producing v(2t)|1⟩ after the second rotations. The overlap is cos(t)sin(b). Both the exact and leading-Schmidt product approximations give K=1/4. Every discarded squared singular value is zero in exact arithmetic and the leading eigenspace is isolated.

Immediately after the first CNOT, the source derivative is |1⟩Xv(b)/2. The rank-one projection retains just |1⟩v(b)sin(b)/2 at the product point. After the second local rotations the missing tangent is |1⟩[|1⟩−sin(b)v(2b)]/2, since Ry(b)Xv(b)=|1⟩. Taking its overlap with the target and differentiating the squared amplitude gives

    K′exact − K′cap1 = cos(t) sin(t) sin(b) cos²(b) = √2/8.

The retained derivative also includes the second tied rotation of the control, so

    K′cap1 = cos(t) sin(t) sin²(b) [1+sin(b)] = (1+1/√2)/4.

For a real scalar optimizer witness, use Huber(K,0; δ=1) plus (a−c)²/2 with c=(K′exact+K′cap1)/8. The Huber derivative is K K′=K′/4. The common quadratic therefore places the two objective derivatives at opposite signs. The first bias-corrected Adam update with learning rate .001 and eps=1e−8 takes opposite directions. This local control shows that a universal criterion based on forward error or discarded mass alone fails, even with a simple spectrum, a finite actual optimizer update and the very same four-wire fidelity used in the paired experiments. Its deliberately chosen quadratic is auxiliary to the measured MNIST and WikiText objectives. The source was derived after the first MNIST seed. It cannot estimate the frequency of these conditions on data.

[Executable dense, generic TN-005 and vectorized cap-one comparison](zero_error_witness.py)
