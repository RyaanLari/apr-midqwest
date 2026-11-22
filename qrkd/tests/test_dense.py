"""Regression checks specific to the public dense pair and diagnostic VJP entry points."""
import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None,"PyTorch required for the optional dense module")
class DenseTests(unittest.TestCase):
    def setUp(self):
        from qrkd import dense
        self.dense = dense
        self.x = torch.tensor([[0.,0.],[math.pi/2,0.]], dtype=torch.float64,requires_grad=True)
        self.pairs = torch.tensor([[0,1],[1,1],[0,1]])

    def test_known_order_and_projection(self):
        for r,m,expected in [
            (1,"fidelity",[.5,1,.5]),(2,"fidelity",[.25,1,.25]),(1,"first_wire_hs",[.5,.5,.5]),
        ]:
            spec = self.dense.KernelSpec(2,r,m)
            out = self.dense.pair_values(self.x,self.pairs,spec)
            torch.testing.assert_close(out.values,self.x.new_tensor(expected),rtol=0,atol=3e-13)
            self.assertEqual(out.metadata["encoded_distinct_rows"],2)
            self.assertEqual(out.metadata["pair_occurrences"],3)
            self.assertEqual(out.metadata["logical_cnot_gates"],2*r)
            self.assertTrue(out.values.requires_grad)

    def test_empty_bank_and_empty_pairs(self):
        spec = self.dense.KernelSpec(2)
        pairs = torch.empty((0,2),dtype=torch.long)
        for n in [0,3]:
            bank = torch.zeros(n,4,dtype=torch.float64,requires_grad=True)
            result = self.dense.pair_values(bank,pairs,spec)
            self.assertEqual(tuple(result.values.shape),(0,))
            self.assertEqual(result.metadata["encoded_distinct_rows"],0)
            result.values.sum().backward()
            self.assertTrue(torch.equal(bank.grad,torch.zeros_like(bank)))
            vjp=self.dense.input_vjp(bank,pairs,bank.new_empty(0),spec)
            self.assertTrue(torch.equal(vjp,torch.zeros_like(bank)))

    def test_diagnostic_does_not_write_leaf_grad(self):
        spec = self.dense.KernelSpec(2)
        coeff = self.x.new_tensor([-1.,2.,.75])
        with torch.no_grad():
            gradient = self.dense.input_vjp(self.x,self.pairs,coeff,spec)
        self.assertIsNone(self.x.grad)
        self.assertGreater(gradient.abs().max().item(),.01)
        self.assertEqual(gradient.dtype,self.x.dtype)

    def test_projected_dtype_survives_autocast(self):
        x = self.x.detach().float()
        spec = self.dense.KernelSpec(2,1,"first_wire_hs")
        with torch.autocast("cpu",dtype=torch.bfloat16):
            result = self.dense.pair_values(x,self.pairs,spec)
        self.assertEqual(result.values.dtype,torch.float32)
        torch.testing.assert_close(result.values,x.new_tensor([.5,.5,.5]),rtol=0,atol=3e-6)

    def test_unsupported_and_malformed_inputs(self):
        spec=self.dense.KernelSpec(2)
        for args in [(0,), (11,), (2,2,"first_wire_hs"), (2,3), (True,)]:
            with self.assertRaises(ValueError):
                self.dense.KernelSpec(*args)
        for bank, pairs in [(self.x.long(),self.pairs),(self.x,self.pairs.float()),
                            (self.x,self.pairs.flatten()),(self.x[:,:1],self.pairs),
                            (self.x*float("nan"),self.pairs),(self.x.new_zeros(2,0),self.pairs)]:
            with self.assertRaises(ValueError):
                self.dense.pair_values(bank,pairs,spec)
        with self.assertRaisesRegex(ValueError,"overflow"):
            self.dense.pair_values(torch.full((2,4),torch.finfo(torch.float32).max),self.pairs,spec)
        for bad in [-1,2]:
            with self.assertRaises(IndexError):
                self.dense.pair_values(self.x,torch.tensor([[0,bad]]),spec)
        with self.assertRaises(ValueError):
            self.dense.input_vjp(self.x,self.pairs,torch.ones(2),spec)
        with self.assertRaises(ValueError):
            self.dense.pair_values(self.x,self.pairs,spec,"shots")
