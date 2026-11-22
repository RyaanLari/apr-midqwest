import unittest
import numpy as np
import torch
from qiskit.quantum_info import Operator
from models import Quixer, qiskit_features
from uff_variants import UffQuixer, VARIANTS

class UffTests(unittest.TestCase):
    def test_all_variants(self):
        x=torch.randint(65,(5,16))
        reference=UffQuixer('ring_2',42)
        for name in VARIANTS:
            with self.subTest(name=name):
                m=UffQuixer(name,42)
                for key,value in reference.state_dict().items():
                    if key!='ff_angles':
                        torch.testing.assert_close(value,m.state_dict()[key],rtol=0,atol=0)
                u=m.final_unitary()
                torch.testing.assert_close(u.mH@u,torch.eye(8,dtype=torch.complex64),atol=1e-6,rtol=1e-6)
                np.testing.assert_allclose(u.detach().numpy(),Operator(m.final_qiskit_circuit()).data,atol=1e-6)
                np.testing.assert_allclose(m.features(x).detach().numpy(),qiskit_features(m,x),atol=1e-6)
                m(x).square().mean().backward()
                for key,param in m.named_parameters():
                    self.assertIsNotNone(param.grad,key)
                    self.assertTrue(torch.isfinite(param.grad).all(),key)
                if name=='identity':
                    self.assertIsNone(m.ff_angles)
                    torch.testing.assert_close(u,torch.eye(8,dtype=torch.complex64))
        torch.manual_seed(42)
        old=Quixer()
        torch.testing.assert_close(old(x),reference(x),atol=1e-6,rtol=1e-6)

if __name__=='__main__': unittest.main()
