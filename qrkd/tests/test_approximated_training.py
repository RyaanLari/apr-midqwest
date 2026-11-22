"""Regression tests for the batched normalized rank-one chart and its actual VJP."""
import math
import unittest

import torch
from qrkd import approximated_training as a, truncated_mps as tm


class RankOneTest(unittest.TestCase):
    def test_known_cutoff_and_zero_discard(self):
        x=torch.tensor([[math.pi/2,0,0,0],[.2,.1,0,0]],dtype=torch.float64,requires_grad=True)
        pairs=torch.tensor([[0,1]])
        with self.assertRaises(a.CutoffBoundary):
            a.rank_one(x,pairs,a.SPECS["p1"])
        th=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        # Direct normalized best rank-one CNOT product around zero is |00>.
        c,s=torch.cos(th/2),torch.sin(th/2)
        mat=torch.diag(torch.stack((c,s)))
        exact=(mat.sum()/2).square()
        top=(c/c/2).square()
        self.assertEqual((exact-top).item(),0.)
        self.assertAlmostEqual(torch.autograd.grad(exact-top,th)[0].item(),.25)

    def test_independent_tn005_values_vjp_finite_difference(self):
        gen=torch.Generator().manual_seed(317)
        for kernel,spec in a.SPECS.items():
            x=torch.randn(9,12,dtype=torch.float64,generator=gen,requires_grad=True)
            ix=torch.tensor([[0,1],[3,6],[1,0],[5,5],[0,1],[8,7]])
            cot=torch.tensor([.2,-.5,1.5,-.3,.7,-2.],dtype=x.dtype)
            def f(z): return a.rank_one(z,ix,spec)
            k=f(x)
            y=tm.pair_values(x,ix,spec,tm.TruncationSpec(1)).values
            self.assertLess((k-y).abs().max().item(),3e-10)
            g=torch.autograd.grad(k@cot,x)[0]
            h=torch.autograd.grad(y@cot,x)[0]
            self.assertLess((g-h).abs().max().item(),3e-10)
            direction=torch.randn(x.shape,dtype=x.dtype,generator=gen)
            fd=((f(x+1e-6*direction)-f(x-1e-6*direction))@cot)/2e-6
            self.assertLess(abs((g*direction).sum().item()-fd.item()),3e-6)
            # Equality of row diagonals changes sign chart; simple spectrum remains differentiable.
            z=torch.tensor([[math.pi/2,.7,-.9,.11],[.4,-.3,.22,.3]],dtype=x.dtype,requires_grad=True)
            directed=torch.tensor([[0,1]])
            k0=a.rank_one(z,directed,spec)
            k1=tm.pair_values(z,directed,spec,tm.TruncationSpec(1)).values
            h0=torch.autograd.grad(k0.sum(),z)[0]
            h1=torch.autograd.grad(k1.sum(),z)[0]
            self.assertLess((h0-h1).abs().max().item(),3e-10)
