"""Targeted MPS contract and gradient regressions."""
import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,"optional Torch MPS tests")
class MPSTests(unittest.TestCase):
    def setUp(self):
        from qrkd import dense,mps
        self.dense,self.mps=dense,mps

    def test_mps_has_explicit_site_tensors(self):
        x=torch.zeros((3,8),dtype=torch.float64)
        sites=self.mps.encode_state(x,8,3)
        bonds=[s.shape[-1] for s in sites[:-1]]
        self.assertEqual(bonds,[2,4,8,8,8,4,2])
        self.assertTrue(all(s.ndim==4 and s.shape[0]==3 and s.shape[2]==2 for s in sites))
        self.assertEqual(sites[0].shape[1],1)
        self.assertEqual(sites[-1].shape[-1],1)

    def test_compute_both_modes_at_degeneracy(self):
        x=torch.tensor([[math.pi/2,0],[0,0],[.3,-.8]],dtype=torch.float64)
        pairs=torch.tensor([[0,0],[0,2],[1,0],[0,2]])
        w=x.new_tensor([-.3,1.2,-.4,.5])
        for measurement,r in [("fidelity",1),("fidelity",2),("first_wire_hs",1)]:
            spec=self.dense.KernelSpec(2,r,measurement)
            target=self.dense.input_vjp(x,pairs,w,spec)
            for mode in [self.mps.BACKEND,self.mps.FULL_BACKEND]:
                got=self.mps.input_vjp(x,pairs,w,spec,mode)
                torch.testing.assert_close(got,target,atol=6e-12,rtol=0)
                self.assertIsNone(x.grad)
        purity=self.mps.pair_values(x,pairs,self.mps.KernelSpec(2,1,"first_wire_hs"))
        self.assertAlmostEqual(purity.values[0].item(),.5,places=13)

    def test_noncontiguous_and_autocast(self):
        x=torch.tensor([[.1,.2,.3,.4],[.9,.8,.7,.6]]).T
        pairs=torch.tensor([[0,1],[1,3]])
        spec=self.dense.KernelSpec(2,2)
        reference=self.dense.pair_values(x,pairs,spec)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            result=self.mps.pair_values(x,pairs,spec)
        self.assertEqual(result.values.dtype,x.dtype)
        torch.testing.assert_close(result.values,reference.values,atol=2e-5,rtol=0)

    def test_empty_and_invalid(self):
        p=torch.empty((0,2),dtype=torch.long)
        s=self.mps.KernelSpec(12)
        x=torch.zeros(0,12,requires_grad=True)
        y=self.mps.pair_values(x,p,s)
        self.assertEqual(y.values.shape,(0,))
        y.values.sum().backward()
        self.assertEqual(x.grad.shape,(0,12))
        with self.assertRaises(IndexError):
            self.mps.pair_values(x,torch.tensor([[0,0]]),s)
        with self.assertRaises(ValueError):
            self.mps.KernelSpec(12,2,"first_wire_hs")
        with self.assertRaises(ValueError):
            self.mps.encode_state(x,12,5)
