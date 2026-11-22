import unittest

try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch required")
class AnalyticTests(unittest.TestCase):
    def test_odd_transfer_and_signed_gradient(self):
        from qrkd import analytic,dense
        spec=dense.KernelSpec(3,2)
        x=torch.tensor([[.4,-.1,.32,.02,.5,.04],[-.7,.1,.26,.4,-.35,.11]],dtype=torch.float64)
        p=torch.tensor([[1,0],[0,1],[1,1],[1,0]])
        c=x.new_tensor([1,.25,-.125,-.75])
        torch.testing.assert_close(analytic.pair_values(x,p,spec).values,dense.pair_values(x,p,spec).values,rtol=0,atol=3e-13)
        torch.testing.assert_close(analytic.input_vjp(x,p,c,spec),dense.input_vjp(x,p,c,spec),rtol=0,atol=1e-12)

    def test_empty_and_negative_index(self):
        from qrkd import analytic
        spec=analytic.KernelSpec(64,2)
        x=torch.zeros((0,128),dtype=torch.float64,requires_grad=True)
        p=torch.empty((0,2),dtype=torch.long)
        v=analytic.pair_values(x,p,spec).values
        v.sum().backward()
        self.assertEqual(x.grad.shape,x.shape)
        with self.assertRaises(IndexError):
            analytic.pair_values(x,torch.tensor([[-1,0]]),spec)
