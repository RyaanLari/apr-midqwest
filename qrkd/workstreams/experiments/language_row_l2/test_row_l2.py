"""Fit-free checks of the prepared row-L2 normalization and runtime guards."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from route import native_with_row_l2
from run_l2 import ARM, TAPE, check_signal, module, no_fit_result, sha, FROZEN


def signal(ratios,device="cpu"):
    rows=[{"anchor_index":i,"roster_sha256":str(i),"owned_targets":10+i,"ordinary_l2":2.,
           "native_weighted_l2":.002,"row_l2_weighted_l2":2*x,"identity_verified":True,"scalars_finite":True}
          for i,x in enumerate(ratios)]
    med=statistics.median(ratios)
    return {"seed":209837,"fit_tape_sha256":TAPE,"model_updates":0,"development_scores":0,"device":device,
       "anchors":rows,"decision":{"fixed_coefficient":.025,"lower":.01,"upper":.10,
       "four_row_l2_to_base_ratios":ratios,"median_row_l2_to_base":med,"inside_registered_band":.01<=med<=.10},
       "wall_s_synchronized":2.,"physical_fit_only_target_presentations":46}


WITNESS=[{"batch_sha256":str(i),"owned_targets":10+i} for i in range(4)]


class Eligibility(unittest.TestCase):
    def test_inclusive_identity_guard(self):
        for edge in (.01,.10):
            for device in ("cpu","cuda:0"):
                self.assertEqual(check_signal(signal([edge]*4,device),WITNESS,device.split(":")[0]),(edge,True))
        source=signal([.02,.04,.07,.11])
        self.assertEqual(check_signal(source,WITNESS,"cpu"),(.05500000000000001,True))
        for key,value in (("roster_sha256","changed"),("ordinary_l2",0.),("row_l2_weighted_l2",float("nan")),
                          ("identity_verified",False),("owned_targets",99)):
            bad=deepcopy(source)
            bad["anchors"][0][key]=value
            with self.assertRaises(ValueError):
                check_signal(bad,WITNESS,"cpu")
        with self.assertRaises(ValueError):
            check_signal(source,WITNESS,"cuda")

    def test_reject_bad_decision_and_preserve_ineligible_zero_fit(self):
        value=signal([.002,.006,.0001,.0021],"cuda:0")
        med,eligible=check_signal(value,WITNESS,"cuda")
        self.assertFalse(eligible)
        bad=deepcopy(value)
        bad["decision"]["inside_registered_band"]=True
        with self.assertRaises(ValueError):
            check_signal(bad,WITNESS,"cuda")
        with patch("run_l2.sha",return_value="binary-hash"),patch("run_l2.Path.exists",return_value=False):
            report=no_fit_result(Path("frozen-run"),NS(attempts=0,eval_attempted=0),med,value)
            self.assertEqual((report["status"],report["calibration_anchors"],report["applied_updates"],
                              report["physical_fit_attempts"],report["development_targets"]),("ineligible",4,0,0,0))
            with self.assertRaises(ValueError):
                no_fit_result(Path("frozen-run"),NS(attempts=0,eval_attempted=1),med,value)

    def test_full_scope_witness(self):
        x=json.loads(ARTIFACTS.fit_witness.read_bytes())
        self.assertEqual(x["native_tape_sha256"],TAPE)
        self.assertEqual(len(x["steps"]),127)
        self.assertEqual(sum(r["owned_targets"] for r in x["steps"]),32976)
        self.assertEqual(sum(r["pair_occurrences"] for r in x["steps"]),507)


class NativeRoute(unittest.TestCase):
    def test_only_the_first_row_and_unmodified_base_are_called(self):
        windows=tuple(object() for _ in range(4))
        spec,losses,empty={"n_qubits":4,"microbatch_rows":1},{"huber_delta":1},{}
        trial=NS(family="trig_r1",slot=0,temperature=2,beta=.5,relation_coefficient=.025,scale=1)
        original=lambda *args:None
        chosen=[]
        native=NS(_semantic_terms=original,evaluate=lambda:None)

        def base(teacher,student,opt,scaler,group,pad,received_spec,received_losses,t,c):
            self.assertIs(group,windows)
            self.assertEqual((teacher,student,opt,scaler,pad),("teacher","student","opt","scaler",7))
            scalar,plan=native._semantic_terms("hs","ht",group[0],t,received_spec,received_losses,c)
            return {"task_ce_sum":10.,"kd_sum":3.,"relation":plan,"relation_value":scalar}
        def replacement(got,hs,ht,w):
            chosen.append((got,hs,ht,w))
            return .3,{"pairs":[(0,1),(0,1)]}
        native.train_update=base
        adapter=native_with_row_l2(native,NS(semantic_terms=replacement))
        out=adapter.train_update("teacher","student","opt","scaler",windows,7,spec,losses,trial,empty)
        self.assertEqual(chosen,[(native,"hs","ht",windows[0])])
        self.assertEqual((out["task_ce_sum"],out["kd_sum"],out["relation_value"]),(10.,3.,.3))
        self.assertIs(adapter.evaluate,native.evaluate)
        self.assertIs(native._semantic_terms,original)
        trial.relation_coefficient=.5
        with self.assertRaises(ValueError):
            adapter.train_update("teacher","student","opt","scaler",windows,7,spec,losses,trial,empty)
        self.assertIs(native._semantic_terms,original)


class Objective(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ARTIFACTS.native_root/"src"))
        import torch
        from qrkd import comparative_language_train, dense
        torch.set_num_threads(1)
        cls.torch=torch
        cls.native=comparative_language_train
        cls.dense=dense
        source=ARTIFACTS.objective
        assert sha(source)==FROZEN["objective.py"]
        cls.obj=module(source,"tested_exact_row_l2_objective")

    def test_independent_epsilon_adjoint_and_radial_invariance(self):
        torch=self.torch
        values=torch.zeros((3,32),dtype=torch.float64)
        values[0,0]=2e-13
        values[2,:3]=torch.tensor([3.,4.,2.],dtype=values.dtype)
        values.requires_grad_()
        result=self.obj.normalize_rows(values)
        inputs=torch.arange(1,97,dtype=values.dtype).reshape(3,32)/96
        (gradient,)=torch.autograd.grad((result*inputs).sum(),values)
        r=torch.linalg.vector_norm(values.detach(),dim=1,keepdim=True)
        z=values.detach()/r.clamp_min(1e-12)
        expected=(inputs-z*(inputs*z).sum(dim=1,keepdim=True))/r.clamp_min(1e-12)
        expected[:2]=inputs[:2]/1e-12
        torch.testing.assert_close(result,z)
        torch.testing.assert_close(gradient,expected)
        self.assertAlmostEqual(float((gradient[-1]*values[-1]).sum().detach()),0.,places=13)
        torch.testing.assert_close(self.obj.normalize_rows(values.detach()[2:]*13),result[2:])

    def test_native_semantic_mask_duplicate_dense_vjp_and_teacher_detachment(self):
        torch=self.torch
        torch.manual_seed(104729)
        spec={"n_qubits":4}
        trial=NS(family="trig_r1",scale=1.)
        for length,valid_positions in ((10,[4,5,6,8]),(7,[4,5])):
            w=NS(ids=tuple(range(71,71+length)),document_id="released-fit-article",start=20,end=20+length,
                 epoch=2,first_target=25)
            x=torch.randn((1,length,64),dtype=torch.float32,requires_grad=True)
            y=torch.randn((1,length,96),dtype=torch.float32,requires_grad=True)
            terms,plan=self.obj.semantic_terms(self.native,x,y,w)
            _,native_plan=self.native._semantic_terms(x,y,w,trial,spec,{"huber_delta":1},{})
            self.assertEqual(plan,native_plan)
            self.assertEqual([p["offset"] for p in plan["keys"]],[20+i for i in valid_positions])
            pairs=torch.tensor(plan["pairs"],dtype=torch.long)
            self.assertEqual(plan["pairs"].count((0,1)),2)
            def normalize(hidden):
                bins=hidden[0,valid_positions,:].reshape(len(valid_positions),32,-1).mean(dim=-1)
                return bins/torch.linalg.vector_norm(bins,dim=1,keepdim=True).clamp_min(1e-12)
            k=lambda a:self.dense.pair_values(a,pairs,self.dense.KernelSpec(4,1,"fidelity")).values
            independent=torch.nn.functional.huber_loss(k(normalize(x)),k(normalize(y.detach())),delta=1.)
            actual=terms["relation"]
            gx,gy=torch.autograd.grad(actual,(x,y),allow_unused=True)
            (ref,)=torch.autograd.grad(independent,(x,))
            self.assertIsNone(gy)
            torch.testing.assert_close(actual,independent,atol=3e-6,rtol=0)
            torch.testing.assert_close(gx,ref,atol=3e-7,rtol=0)
            self.assertGreater(float(gx.abs().max()),0)
            self.assertEqual(torch.count_nonzero(gx[0,[i for i in range(length) if i not in valid_positions]]).item(),0)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("native-root","objective","fit-witness"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    ARTIFACTS=parser.parse_args()
    unittest.main(argv=[sys.argv[0]])
