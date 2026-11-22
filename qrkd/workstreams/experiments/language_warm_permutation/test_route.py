"""CPU-only native semantic controls on the authorized fit tape and synthetic hidden rows."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from route import native_displaced,scores,semantic_plan,vector_sha
from run_permuted import ASSIGNMENT,PINS,module,sha


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path[:0]=[str(ARGS.native/"scripts"),str(ARGS.native/"src"),str(ARGS.utility)]
        import run_comparative_language as base
        from qrkd import comparative_language_train as native
        from run import training_tape
        from tokenizers import Tokenizer
        import torch
        torch.set_num_threads(1)
        train,_,_=base.load_lane(ARGS.ledger,"train",Tokenizer.from_file(str(ARGS.tokenizer)),vocab=50257)
        reg=base.read_json(ARGS.native/"configs/experiments/base002_registration.json")
        batches,tape,_=training_tape(train,reg,254)
        assert sha(ARGS.bank)==PINS["target_bank.py"]
        cls.api=module(ARGS.bank,"original_permutation_bank_for_smoke")
        cls.plan=cls.api.make_plan(ARGS.witness)
        cls.base,cls.native,cls.torch=base,native,torch
        cls.batches=batches
        cls.spec=reg["native_training"]["language"]
        cls.defs=reg["losses"]
        cls.trial=NS(family="trig_r1",slot=0,beta=.5,temperature=2,relation_coefficient=4,scale=1)

    def features(self,batch):
        torch=self.torch
        g=torch.Generator().manual_seed(103)
        L=len(batch[0].ids)
        return [torch.randn((1,L,w),generator=g,requires_grad=True) for w in (384,768)]

    def bank(self,source,first_value):
        torch=self.torch
        contents={}
        for row in self.plan["rows"]:
            step=row["step"]
            if row["pair_occurrences"]:
                a=.05+step/500.
                contents[step]=torch.tensor((a,a+.13,a,.6),dtype=torch.float32)
            else:
                contents[step]=torch.empty(0,dtype=torch.float32)
        contents[source]=first_value.detach()
        bank=self.api.TargetBank.from_ordered(self.plan,contents)
        return bank,bank.receipt()

    def fake_update_for(self,hs,ht,record):
        def update(teacher,student,optimizer,scaler,windows,pad,spec,definitions,trial,calibration):
            record["base_teacher_pointer_present"]=teacher=="original teacher actor"
            t,s=self.native._semantic_terms(hs,ht,windows[0],trial,spec,definitions,calibration)
            return {"task_ce_sum":17.,"kd_sum":19.,"relation":s,"term":t}
        return update

    def original(self,hs,ht,window):
        native=self.native
        support=semantic_plan(native,window)
        sb,tb,keys=native._banks(hs,ht,window)
        self.assertEqual([asdict(k) for k in keys],support["keys"])
        ii=native.features.indexed_pairs(sb.keys,support["pairs"])
        paired=native.features.pair_features(tb,sb,ii)
        return (scores(native,sb.values,paired.student_indices,self.trial,self.defs,"student"),
                scores(native,tb.values,paired.teacher_indices,self.trial,self.defs,"teacher"))

    def test_actual_signed_b4_keeps_base_and_replaces_only_detached_teacher_vector(self):
        torch=self.torch
        batch=self.batches[127]
        hs,ht=self.features(batch)
        student,factual=self.original(hs,ht,batch[0])
        bank,receipt=self.bank(128,factual)
        self.assertEqual(receipt["plan_sha256"],ASSIGNMENT)
        self.assertTrue(receipt["vector_marginals_equal"] and receipt["edge_role_marginals_equal"])
        self.assertEqual((receipt["active"],receipt["cross_article"]),(126,111))
        first=self.plan["rows"][0]
        self.assertEqual(first["donor_step"],184)
        replacement=bank.lookup(128,first["batch_sha256"],first["relation_sha256"],like=student)
        self.assertEqual(float(replacement[0]),float(replacement[2]))
        native_loss=self.native._semantic_terms(hs,ht,batch[0],self.trial,self.spec,self.defs,{})[0]["relation"]
        torch.testing.assert_close(native_loss,self.native.baselines.relation_loss(student,factual,delta=1.))
        adapter=native_displaced(self.base,self.native,bank,self.plan,receipt,self.batches)
        observed={}
        original_callback=self.native._semantic_terms
        with patch.object(self.native,"train_update",self.fake_update_for(hs,ht,observed)):
            value=adapter.train_update("original teacher actor",None,None,None,batch,50256,self.spec,
                                       self.defs,self.trial,{})
        self.assertTrue(observed["base_teacher_pointer_present"])
        self.assertEqual((value["task_ce_sum"],value["kd_sum"]),(17.,19.))
        ref=torch.nn.functional.huber_loss(student,replacement)
        torch.testing.assert_close(value["term"]["relation"],ref)
        self.assertNotEqual(float(value["term"]["relation"].detach()),float(native_loss.detach()))
        g,t=torch.autograd.grad(value["term"]["relation"],(hs,ht),allow_unused=True)
        self.assertIsNone(t)
        self.assertGreater(float(g.abs().max()),0.)
        self.assertEqual(value["relation"]["target_control"]["aligned_sha256"],vector_sha(factual))
        self.assertIs(self.native._semantic_terms,original_callback)
        with patch.object(self.native,"train_update",self.fake_update_for(hs,ht*0.,{})), self.assertRaises(ValueError):
            adapter.train_update("original teacher actor",None,None,None,batch,50256,self.spec,self.defs,self.trial,{})
        self.assertIs(self.native._semantic_terms,original_callback)

    def test_native_empty_step_retains_base_without_target_or_edge(self):
        torch=self.torch
        batch=self.batches[163]
        hs,ht=self.features(batch)
        bank,receipt=self.bank(164,torch.empty(0))
        adapter=native_displaced(self.base,self.native,bank,self.plan,receipt,self.batches)
        with patch.object(self.native,"train_update",self.fake_update_for(hs,ht,{})):
            value=adapter.train_update("original teacher actor",None,None,None,batch,50256,self.spec,
                                       self.defs,self.trial,{})
        self.assertEqual(value["term"],{})
        self.assertEqual(value["relation"]["pairs"],[])
        self.assertIsNone(value["relation"]["target_control"]["donor_step"])
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("native","utility","ledger","tokenizer","bank","witness"):
        parser.add_argument("--"+arg,required=True,type=lambda s:Path(s).resolve())
    ARGS=parser.parse_args()
    unittest.main(argv=[sys.argv[0]])
