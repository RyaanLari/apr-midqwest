import unittest

import torch
from qrkd import surrogate_trial as st


class SurrogateTrajectoryTests(unittest.TestCase):
    def test_shift_and_exact_raw_derivative(self):
        x=torch.rand(7,12,4,4,dtype=torch.float64,generator=torch.Generator().manual_seed(432))
        z=st.image_view(x,True)
        self.assertEqual(z.shape,x.shape)
        self.assertTrue((z[:,:,:,:2]==0).all())
        self.assertTrue(torch.equal(z[:,:,:,2:],.7*x[:,:,:,:-2]))
        pairs=torch.tensor([[0,1],[2,2],[3,4],[1,0],[0,1]])
        a,g=st.paired_jacobian(x,pairs,st.frozen_map("DIRECT"))
        b,h=st.paired_jacobian(x,pairs,st.frozen_map("STRUCT"))
        self.assertLess((a-b).abs().max().item(),1e-10)
        self.assertLess((g-h).abs().max().item(),1e-9)

    def test_normalized_landmark_fit_keeps_graph(self):
        gen=torch.Generator().manual_seed(179)
        early=torch.rand(16,12,4,4,dtype=torch.float64,generator=gen)
        mapping,spectrum=st.refit_map(early)
        self.assertEqual(len(spectrum),16)
        student=torch.rand(8,12,4,4,dtype=torch.float32,generator=gen,requires_grad=True)
        teacher=early[:8].float()
        pairs=torch.tensor([[0,1],[2,3],[6,5],[1,0]])
        loss=st.loss(student,teacher,pairs,None,"ONLINE16",{"student":mapping,"teacher":mapping},{})
        gradient,=torch.autograd.grad(loss,student)
        self.assertGreater(gradient.norm().item(),0.)
        self.assertFalse(teacher.requires_grad)
