import unittest
import math
import torch
import numpy as np
from uff_variants import UffQuixer
from initialization import initialize, SCHEMES
from models import qiskit_features

class InitializationTests(unittest.TestCase):
    def test_reproducibility_and_isolation(self):
        changed={'original':set(),'w_xavier':{'projection.weight'},'w_orthogonal':{'projection.weight'},'b_random':{'magnitudes','phases'},'c_dirichlet':{'coefficients'}}
        for variant in ('local_euler','ring_2'):
            base=UffQuixer(variant,42).state_dict()
            for scheme in SCHEMES:
                with self.subTest(variant=variant,scheme=scheme):
                    m=initialize(UffQuixer(variant,42),scheme,42)
                    again=initialize(UffQuixer(variant,42),scheme,42)
                    actual=set()
                    for k,v in m.state_dict().items():
                        torch.testing.assert_close(v,again.state_dict()[k],rtol=0,atol=0)
                        if not torch.equal(v,base[k]): actual.add(k)
                    self.assertEqual(actual,changed[scheme])
                    x=torch.randint(65,(4,16))
                    np.testing.assert_allclose(m.features(x).detach().numpy(),qiskit_features(m,x),atol=2e-6)
                    m(x).square().mean().backward()
                    for name,param in m.named_parameters():
                        self.assertTrue(torch.isfinite(param.grad).all(),name)
                    if scheme=='w_orthogonal':
                        w=m.projection.weight
                        torch.testing.assert_close(w@w.T,torch.eye(12)/3,atol=2e-7,rtol=1e-6)
                    if scheme=='w_xavier':
                        self.assertLessEqual(m.projection.weight.abs().max(),math.sqrt(6/28))
                    if scheme=='c_dirichlet':
                        self.assertTrue((m.coefficients>0).all())
                        torch.testing.assert_close(m.coefficients.sum(),torch.tensor(1.))

if __name__=='__main__': unittest.main()
