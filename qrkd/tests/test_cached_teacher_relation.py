"""EXT-005 immutable semantic targets and exact classical input/weight derivatives."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch"):
    import torch
    from qrkd.cached_teacher_relation import CLASSICAL_TARGET, QUANTUM_TARGET, TargetCache, TargetContext
    from qrkd.cached_teacher_relation import cached_rbf_loss, generate_targets


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class OfflineRelationTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TargetContext("a"*64,"b"*64,"fit","fixed","conv3","raw4",QUANTUM_TARGET)
        self.keys = ("img-A","img-B","img-C")
        self.pairs = (("img-A","img-B"),("img-B","img-A"),("img-C","img-A"),("img-C","img-C"))
        self.teacher = torch.tensor([[.2,-.5,.3,.7],[-.6,.4,-.2,.1],[.8,-.7,.2,.4]],
                                    dtype=torch.float64,requires_grad=True)
        self.cache = generate_targets(self.teacher,self.keys,self.pairs,context=self.ctx)

    def test_vjp_finite_difference_and_live_weight(self):
        x = torch.tensor([[.5,-.1],[-.4,.8],[.2,.3]],dtype=torch.float64)
        w = torch.tensor([[.7,-.3,.1],[.4,.8,-.5]],dtype=torch.float64,requires_grad=True)
        z = x @ w
        loss = cached_rbf_loss(z,self.keys,self.pairs,self.cache,context=self.ctx)
        gz,gw = torch.autograd.grad(loss,(z,w))
        manual = torch.zeros_like(z)
        for a,b in self.pairs:
            i,j=self.keys.index(a),self.keys.index(b)
            delta=z[i].detach()-z[j].detach()
            pred=torch.exp(-delta.square().sum()/3)
            target=self.cache.entries[tuple(sorted((a,b)))]
            derivative=-2*delta*pred*(pred-target).clamp(-1,1)/(3*len(self.pairs))
            manual[i]+=derivative
            manual[j]-=derivative
        torch.testing.assert_close(gz,manual,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(gw,x.T@manual,atol=1e-13,rtol=1e-13)
        self.assertGreater(float(gw.norm()),1e-6)
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                move=torch.zeros_like(w)
                move[i,j]=1e-5
                eval_at=lambda a: cached_rbf_loss(x@a,self.keys,self.pairs,self.cache,context=self.ctx)
                finite=(eval_at(w.detach()+move)-eval_at(w.detach()-move))/(2e-5)
                self.assertLess(abs(float(finite-gw[i,j])),1e-9)
        self.assertIsNone(self.teacher.grad)

    def test_order_integrity_and_serialization(self):
        cache=self.cache
        self.assertEqual(len(cache.entries),3)
        self.assertAlmostEqual(cache.entries[("img-C","img-C")],1,places=12)
        z=self.teacher.detach().clone().requires_grad_()
        original=cached_rbf_loss(z,self.keys,self.pairs,cache,context=self.ctx)
        flipped=cached_rbf_loss(z.flip(0),self.keys[::-1],self.pairs,cache,context=self.ctx)
        torch.testing.assert_close(original,flipped,atol=0,rtol=0)
        wrong=replace(self.ctx,kernel=CLASSICAL_TARGET)
        with self.assertRaises(ValueError):
            cache.lookup(self.pairs,context=wrong,like=z)
        with self.assertRaises(KeyError):
            cache.lookup([("img-B","img-C")],context=self.ctx,like=z)
        with self.assertRaises(TypeError):
            cache.entries[("img-A","img-C")]=0.
        with TemporaryDirectory() as scratch:
            path=Path(scratch)/"target.json"
            receipt=cache.save(path)
            self.assertEqual(cache.entries,TargetCache.load(path,sha256=receipt,context=self.ctx).entries)
            with self.assertRaises(FileExistsError):
                cache.save(path)
            with self.assertRaises(ValueError):
                TargetCache.load(path,sha256=receipt,context=wrong)
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                TargetCache.load(path,sha256=receipt,context=self.ctx)
