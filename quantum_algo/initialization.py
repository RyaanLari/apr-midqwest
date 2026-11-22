"""One-factor initialization changes; parameterizations stay unchanged during training."""
import math
import numpy as np
import torch

SCHEMES = ('original', 'w_xavier', 'w_orthogonal', 'b_random', 'c_dirichlet')
DESCRIPTIONS = {
 'original': 'W entries Uniform(-0.25,0.25); a_j=0.1*j; phases=0; c=(0.1,0.5,0.25,0.15).',
 'w_xavier': 'Only W changes: Xavier uniform, bounds ±sqrt(6/(16+12)) ≈ ±0.46291, gain 1.',
 'w_orthogonal': 'Only W changes: orthogonal rows, gain sqrt(1/3), matching original expected row squared norm.',
 'b_random': 'Only b initialization changes: a_j iid Normal(0,0.5²), phases iid Uniform(-pi,pi); b=softmax(a)*exp(i*phase).',
 'c_dirichlet': 'Only c changes: Dirichlet(alpha=(1,5,2.5,1.5)), mean=(0.1,0.5,0.25,0.15).',
}


@torch.no_grad()
def initialize(model, scheme, seed):
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    # Dedicated streams decouple initialization draws from model/training RNG.
    g = torch.Generator().manual_seed(seed+20000)
    if scheme=='w_xavier':
        torch.nn.init.xavier_uniform_(model.projection.weight, generator=g)
    elif scheme=='w_orthogonal':
        torch.nn.init.orthogonal_(model.projection.weight, gain=math.sqrt(1/3), generator=g)
    elif scheme=='b_random':
        model.magnitudes.copy_(torch.randn(16,generator=g)*.5)
        model.phases.copy_((torch.rand(16,generator=g)*2-1)*math.pi)
    elif scheme=='c_dirichlet':
        c=np.random.default_rng(seed+30000).dirichlet([1,5,2.5,1.5])
        model.coefficients.copy_(torch.tensor(c,dtype=model.coefficients.dtype))
    return model
