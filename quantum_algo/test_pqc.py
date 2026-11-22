import unittest
import numpy as np
import torch
from qiskit.quantum_info import Operator
from compare_pqc import AxisQuixer,CASES
from models import qiskit_features

class PQCTests(unittest.TestCase):
 def test_axes(self):
  for name in CASES:
   with self.subTest(axes=name):
    m=AxisQuixer(name,42);a=torch.randn(7,12);u=m.character_unitaries(a)
    for i in range(7):np.testing.assert_allclose(u[i].detach().numpy(),Operator(m.character_qiskit(a[i])).data,atol=1e-6)
    torch.testing.assert_close(u.mH@u,torch.eye(8,dtype=torch.complex64).expand(7,8,8),atol=1e-6,rtol=1e-6)
    x=torch.randint(65,(8,16));f=m.features(x)
    np.testing.assert_allclose(f.detach().numpy(),qiskit_features(m,x),atol=2e-6)
    if name.startswith('z_'):torch.testing.assert_close(f,f[0].expand_as(f),atol=1e-6,rtol=1e-6)
    m(x).square().mean().backward()
    self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
if __name__=='__main__':unittest.main()
