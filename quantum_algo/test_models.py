import unittest
import numpy as np
import torch
from qiskit.quantum_info import Operator
from models import Quixer, Transformer, circuit, qiskit_circuit, qiskit_features


class ModelTests(unittest.TestCase):
    def test_unitary_and_qiskit_ordering(self):
        torch.manual_seed(9)
        angles = torch.randn(5, 12)
        actual = circuit(angles)
        for i, a in enumerate(angles):
            np.testing.assert_allclose(actual[i].numpy(), Operator(qiskit_circuit(a)).data, atol=5e-7)
        torch.testing.assert_close(actual.mH @ actual, torch.eye(8,dtype=torch.complex64).expand(5,8,8), atol=1e-6,rtol=1e-6)

    def test_features_and_gradients(self):
        torch.manual_seed(7)
        model = Quixer()
        tokens = torch.randint(65,(8,16))
        f = model.features(tokens)
        self.assertLessEqual(f.abs().max().item(),1.000001)
        np.testing.assert_allclose(f.detach().numpy(),qiskit_features(model,tokens),atol=1e-6)
        torch.nn.functional.cross_entropy(model(tokens),torch.arange(8)).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad,name)
            self.assertTrue(torch.isfinite(parameter.grad).all(),name)
            self.assertGreater(parameter.grad.abs().sum().item(),0,name)

    def test_causal_mask(self):
        model = Transformer().eval()
        x = torch.randint(65,(2,16))
        y = x.clone()
        y[:,8:] = (y[:,8:]+1)%65
        with torch.no_grad():
            a=model.block(model.embedding(x)+model.position,src_mask=model.mask)
            b=model.block(model.embedding(y)+model.position,src_mask=model.mask)
        torch.testing.assert_close(a[:,:8],b[:,:8])


if __name__=='__main__':
    unittest.main()
