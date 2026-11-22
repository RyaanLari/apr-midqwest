"""Separate finite-function, derivative and accounting controls; no study bank needed."""
from common import *
from decide import break_even
from evaluate import gradient_scores

rng=torch.Generator().manual_seed(6852)
for target,width in ((sur.EASY,4),(sur.STRONG,8)):
    x=torch.randn(9,width,generator=rng)
    y=torch.randn(9,width,generator=rng)
    dense=sur.Surrogate("DIRECT",target)
    structured=sur.Surrogate("STRUCT",target)
    left=sur.endpoint_values_grads(dense,x,y)
    right=sur.endpoint_values_grads(structured,x,y)
    for a,b in zip(left,right):
        assert torch.max(abs(a-b))<1e-10
    assert torch.allclose(left[0],dense(y,x))
    # Distinct sampled raw operands have nonzero derivatives; constant Gram cannot pass.
    constant=sur.Surrogate("ZERO",target)
    _,cz,cy=sur.endpoint_values_grads(constant,x,y)
    assert not cz.any() and not cy.any() and left[1].norm()>1e-2
    duplicate=x[:1].expand(8,width)
    model,eig=sur.make_nystrom(target,duplicate)
    assert model.transform.shape[1]==1
    assert model(x,y).isfinite().all()
    rf1,_=sur.make_rf(target,x);rf2,_=sur.make_rf(target,x)
    assert torch.equal(rf1.freq,rf2.freq)
    step=1e-5
    analytic=right[1][0,0]
    dx=torch.zeros_like(x);dx[0,0]=step
    fd=((dense(x+dx,y)-dense(x-dx,y))/(2*step))[0]
    assert abs(analytic-fd)<1e-7
assert break_even(2.,-1.)==3
assert break_even(2.,0.) is None
assert break_even(0.,0.)==1
print("Two independent exact circuits, endpoint gradients, directional differences, rank-one and zero-gradient controls, seeded features, three cost boundaries passed.")
