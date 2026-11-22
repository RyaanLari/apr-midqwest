import unittest
import numpy as np
import torch
from qiskit.quantum_info import Operator,Statevector
from qiskit import QuantumCircuit
from word_model import WordQuixer,VARIANTS
class WordTests(unittest.TestCase):
 def test_gate_and_polynomial(self):
  for variant in VARIANTS:
   m=WordQuixer(variant,qubits=3,vocab=20,context=3).eval();x=torch.tensor([[1,2,3]])
   a=m.projection(m.embedding(x)).detach().numpy()[0]
   us=np.stack([Operator(m.qiskit_token(v)).data for v in a]);b=(m.magnitudes.softmax(0)*torch.exp(1j*m.phases)).detach().numpy()
   matrix=np.einsum('l,lij->ij',b,us);c=m.coefficients.detach().numpy();p=sum(c[k]*np.linalg.matrix_power(matrix,k) for k in range(len(c)))
   v=p[:,0];v/=np.linalg.norm(v);qc=QuantumCircuit(3)
   for q in range(3):
    for j,axis in enumerate('yzy'):getattr(qc,'r'+axis)(float(m.ff_angles[3*q+j].detach()),q)
   state=Statevector(v).evolve(qc)
   from models import paulis
   expected=np.array([np.vdot(state.data,op.numpy()@state.data).real for op in paulis()])
   np.testing.assert_allclose(m.features(x).detach().numpy()[0],expected,atol=2e-6)
   m.train();m(x).square().mean().backward()
   self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
 def test_new_defaults(self):
  m=WordQuixer()
  self.assertEqual(m.context,3)
  self.assertEqual(m.qubits,8)
  self.assertEqual(tuple(m.projection.weight.shape),(40,32))
  self.assertEqual(m.ff_angles.numel(),24)
  torch.testing.assert_close(m.coefficients.detach(),torch.tensor([.025,.35,.30,.025,.30]))
  self.assertEqual(m.magnitudes.numel(),3)
  with self.assertRaises(ValueError):m(torch.zeros(1,32,dtype=torch.long))
 def test_eight_qubits(self):
  m=WordQuixer('ry_mixed').eval();a=torch.randn(1,40);v=torch.randn(1,256,dtype=torch.complex64);v=v/torch.linalg.vector_norm(v,dim=-1,keepdim=True)
  expected=Statevector(v[0].numpy()).evolve(m.qiskit_token(a[0])).data
  np.testing.assert_allclose(m.token_circuit(v,a).numpy()[0],expected,atol=1e-6)
  w=m.projection.weight.detach();torch.testing.assert_close(w.T@w,torch.eye(32)/3,atol=3e-7,rtol=1e-6)
 def test_last_layer_and_legacy(self):
  m=WordQuixer().eval();a=torch.zeros(1,40);a[0,32]=torch.pi
  v=torch.zeros(1,256,dtype=torch.complex64);v[0,0]=1
  out=m.token_circuit(v,a)
  self.assertAlmostEqual(float(out[0,1].abs()),1.,places=6)
  old=WordQuixer(qubits=11,final_ry=False)
  self.assertEqual(tuple(old.projection.weight.shape),(44,32))
if __name__=='__main__':unittest.main()
