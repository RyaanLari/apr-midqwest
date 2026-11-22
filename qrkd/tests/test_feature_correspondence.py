"""Adversarial SPEC-001 fixtures. Requires optional PyTorch for execution."""
import unittest
from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch
    from qrkd.features import (
        ChunkKey, GroupKey, ImageKey, SpatialKey, TokenKey, decode_flat32,
        image_features, indexed_pairs, pair_features, token_features,
    )


@unittest.skipUnless(find_spec("torch") is not None, "PyTorch feature adapters are optional")
class FeatureCorrespondence(unittest.TestCase):
    observations = {}

    def test_native_row_mismatch_and_overflow(self):
        rows = [0, 12, 24, 6144, 24575, 24576, 49151]
        expected_teacher = [(0,0,0),(0,0,12),(0,1,0),(0,256,0),
                            (1,511,23),(2,0,0),(3,511,23)]
        expected_student = [(0,0,0),(0,1,0),(0,2,0),(1,0,0),(3,511,11)]
        teacher = [decode_flat32(r,4,512,768) for r in rows]
        student = [decode_flat32(r,4,512,384) for r in rows[:5]]
        self.assertEqual(teacher, expected_teacher)
        self.assertEqual(student, expected_student)
        for r in rows[5:]:
            with self.assertRaises(IndexError):
                decode_flat32(r,4,512,384)
        agreement = sum(decode_flat32(i,4,512,768)==decode_flat32(i,4,512,384)
                        for i in range(24576))
        self.assertEqual(agreement, 12)
        self.observations["flat32"] = dict(rows=rows, teacher=teacher, student=student,
                                            student_overflows=rows[5:], equal_shared_rows=agreement,
                                            shared_index_count=24576)

    def test_semantic_pair_order_padding_and_context(self):
        a = TokenKey("window-A","doc1",7,3)
        b = TokenKey("window-A","doc1",8,3)
        c = TokenKey("window-B","doc2",7,3)
        d = TokenKey("window-C","doc1",7,3)
        t_meta = [[a,b,None],[c,None,d]]
        s_meta = [[d,None,c],[None,a,b]]
        def make(meta, width):
            codes = {a:1,b:2,c:3,d:4,None:float("nan")}
            return torch.tensor([[codes[k] for k in row] for row in meta],
                                dtype=torch.float64).unsqueeze(-1).expand(-1,-1,width)
        teacher = token_features(make(t_meta,768), t_meta, layer="teacher.final")
        student = token_features(make(s_meta,384), s_meta, layer="student.final")
        pairs = indexed_pairs([a,b,c,d],[(3,0),(0,3),(3,0),(1,1),(2,1)])
        out = pair_features(teacher,student,pairs)
        expected = [[4.,1.],[1.,4.],[4.,1.],[2.,2.],[3.,2.]]
        self.assertEqual(out.teacher[:,:,0].tolist(),expected)
        self.assertEqual(out.student[:,:,0].tolist(),expected)
        self.assertEqual(out.teacher_indices.tolist(),[[3,0],[0,3],[3,0],[1,1],[2,1]])
        self.assertEqual(out.student_indices.tolist(),[[0,2],[2,0],[0,2],[3,3],[1,3]])
        empty = pair_features(teacher,student,[])
        self.assertEqual(tuple(empty.student.shape),(0,2,32))
        masked = token_features(make([[None]],384),[[None]],layer="student.final")
        self.assertEqual(tuple(masked.values.shape),(0,32))
        self.observations["token_pairs"] = dict(teacher_indices=out.teacher_indices.tolist(),
                                                student_indices=out.student_indices.tolist(),
                                                endpoint_values=out.student[:,:,0].tolist())

    def test_ordered_bins_relative_bands_and_prefix_truncation(self):
        k = TokenKey("w","d",9,20)
        def bank(x, bands=1):
            return token_features(x[None,None,:],[[k]],layer="final",bands=bands)
        t = torch.arange(768,dtype=torch.float64)
        s = torch.arange(384,dtype=torch.float64)
        t12, s12 = bank(t,12), bank(s,12)
        self.assertEqual(t12.keys[-1],ChunkKey(k,11))
        self.assertEqual(t12.values[11].tolist(),[704.5+2*i for i in range(32)])
        self.assertEqual(s12.values[11].tolist(),list(range(352,384)))
        self.assertEqual(bank(t).values[0].tolist(),[11.5+24*i for i in range(32)])
        self.assertEqual(bank(s).values[0].tolist(),[5.5+12*i for i in range(32)])
        moved = s.clone()
        moved[-1] += 12
        self.assertTrue(torch.equal(s[:32],moved[:32]))
        delta = bank(moved).values-bank(s).values
        self.assertEqual(delta.tolist(),[[0.]*31+[1.]])
        swapped = s.clone()
        swapped[0],swapped[-1] = s[-1],s[0]
        observed = bank(swapped).values-bank(s).values
        self.assertAlmostEqual(observed[0,0].item(),383/12)
        self.assertAlmostEqual(observed[0,-1].item(),-383/12)
        self.observations["coordinate_control"] = dict(tail_change_in_prefix=0,
            tail_change_in_final_mean=delta[0,-1].item(), swapped_bin_deltas=observed[0,[0,-1]].tolist(),
            teacher_last_band_limits=t12.values[11,[0,-1]].tolist(),
            student_last_band_limits=s12.values[11,[0,-1]].tolist())

    def test_image_group_and_spatial_identity(self):
        a,b,c = [ImageKey(str(i),"view0") for i in range(3)]
        x = torch.arange(3*2*2*3,dtype=torch.float64).reshape(3,2,2,3)
        def bank(data, ids, groups, spatial=False):
            return image_features(data,ids,groups,layer="conv",grid_id="registered-A",spatial=spatial)
        teacher = bank(x,[a,b,c],[[b,a],[c]])
        student = bank(x[[2,1,0],:1],[c,b,a],[[c],[a,b]])
        ab, single = GroupKey((a,b)), GroupKey((c,))
        out = pair_features(teacher,student,[(ab,single)])
        self.assertEqual(out.teacher[0,0].tolist(),list(range(6,18)))
        self.assertEqual(out.student[0,0].tolist(),list(range(6,12)))
        self.assertEqual(out.student_indices.tolist(),[[1,0]])
        ts = bank(x,[a,b,c],[[b,a],[c]],True)
        ss = bank(x[[2,1,0],:1],[c,b,a],[[c],[a,b]],True)
        loc = SpatialKey(ab,1,2)
        neighbor = SpatialKey(single,0,1)
        sp = pair_features(ts,ss,[(loc,neighbor)])
        self.assertEqual(sp.teacher.tolist(),[[[11.,17.],[25.,31.]]])
        self.assertEqual(sp.student.tolist(),[[[11.],[25.]]])
        self.observations["vision"] = dict(group_lengths=[2,1],grouped_chw=out.teacher[0,0].tolist(),
                                           spatial_teacher=sp.teacher.tolist(),spatial_student=sp.student.tolist())

    def test_malformed_metadata_and_invalid_draws(self):
        x = torch.ones((1,2,32))
        k,l = TokenKey("sample","doc",0,3),TokenKey("sample","doc",1,3)
        tk = token_features(x,[[k,l]],layer="x")
        for meta in [[[k,None]],[[TokenKey("new","doc",0,3),l]],
                     [[TokenKey("sample","doc",0,9),l]]]:
            with self.assertRaises(ValueError):
                pair_features(tk,token_features(x,meta,layer="y"),[])
        with self.assertRaises(ValueError):
            token_features(x,[[k,k]],layer="x")
        with self.assertRaises(ValueError):
            token_features(x,[[k]],layer="x")
        with self.assertRaises(ValueError):
            token_features(torch.ones(1,2,33),[[k,l]],layer="x")
        for row,exc in [(-1,ValueError),(2,IndexError),(True,TypeError)]:
            with self.assertRaises(exc):
                indexed_pairs([k,l],[(row,0)])
        with self.assertRaises(ValueError):
            indexed_pairs([k,k],[])
        with self.assertRaises(ValueError):
            decode_flat32(-1,1,2,32)
        with self.assertRaises(KeyError):
            pair_features(tk,tk,[(k,TokenKey("sample","doc",2,3))])
        twice = token_features(torch.ones(1,2,64),[[k,l]],bands=2,layer="x")
        with self.assertRaises(ValueError):
            pair_features(tk,twice,[])
        a,b = ImageKey("a","view"),ImageKey("b","view")
        im = torch.ones(2,1,2,3)
        def banks(v,groups,grid="world"):
            return image_features(v,[a,b],groups,layer="conv",grid_id=grid)
        xg = banks(im,[[a,b]])
        for alt in [banks(im,[[a],[b]]),banks(im.transpose(-1,-2),[[a,b]]),
                    banks(im,[[a,b]],"other")]:
            with self.assertRaises(ValueError):
                pair_features(xg,alt,[])
        for bad in [[[a]],[[a,a],[b]],[[a],[ImageKey("b","flipped")]],[[a,b],[]]]:
            with self.assertRaises(ValueError):
                banks(im,bad)

    def test_student_vjp_with_signed_duplicate_pairs(self):
        a,b = TokenKey("w","d",0,7),TokenKey("w","d",1,9)
        tm,sm = [[a,None,b]],[[b,a,None]]
        teacher_hidden = torch.linspace(-.4,.8,3*768,dtype=torch.float64).reshape(1,3,768).requires_grad_()
        student_hidden = torch.linspace(.7,-.5,3*384,dtype=torch.float64).reshape(1,3,384).requires_grad_()
        direction = torch.sin(torch.arange(student_hidden.numel(),dtype=torch.float64)*.013).reshape_as(student_hidden)
        weights = torch.tensor([1.,-.25,.5,-.75],dtype=torch.float64)
        pairs = [(a,b),(b,a),(a,b),(a,a)]
        teacher = token_features(teacher_hidden,tm,layer="teacher.final")
        def objective(x):
            st = token_features(x,sm,layer="student.final")
            out = pair_features(teacher,st,pairs)
            return (((out.student-out.teacher).square().mean((1,2)))*weights).sum()
        base = objective(student_hidden)
        base.backward()
        grad = student_hidden.grad
        self.assertIsNone(teacher_hidden.grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(),0.001)
        self.assertEqual(torch.count_nonzero(grad[0,2]).item(),0)
        analytic = (grad*direction).sum().item()
        with torch.no_grad():
            fd = ((objective(student_hidden+1e-5*direction)-objective(student_hidden-1e-5*direction))/2e-5).item()
        self.assertGreater(abs(analytic),.001)
        self.assertLessEqual(abs(fd-analytic),1e-8)
        self.observations["student_vjp"] = dict(loss=base.item(),grad_norm=grad.norm().item(),
              analytic_directional=analytic,central_difference=fd,absolute_error=abs(fd-analytic),
              teacher_grad_is_none=teacher_hidden.grad is None,padding_nonzero_grad=0)

    def test_vision_group_scatter_gradient(self):
        a,b,c = [ImageKey(str(i),"view0") for i in range(3)]
        x = torch.ones((3,2,2,3),dtype=torch.float64,requires_grad=True)
        bank = image_features(x,[c,a,b],[[b,a],[c]],layer="conv",grid_id="g",spatial=True)
        loc = SpatialKey(GroupKey((a,b)),1,2)
        solo = SpatialKey(GroupKey((c,)),0,1)
        out = pair_features(bank,bank,[(loc,solo),(loc,loc)])
        self.assertFalse(out.teacher.requires_grad)
        (out.student[0,0].sum()*-3 + out.student[1].sum()).backward()
        expected = torch.zeros_like(x)
        expected[1:,:,1,2] = -.5
        self.assertTrue(torch.equal(x.grad,expected))
