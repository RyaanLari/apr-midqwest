"""Check the exact full tape, native empty support and bounded AMP accounting on CPU."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest

from native_suffix import capacity, check_dose, observed_step
from run_suffix import FULL,PREFIX,SUFFIX,PINS,ARMS,sha

for name in ("RAYON_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"


class CapacityAndTape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path[:0]=[str(ARGS.native_root/"scripts"),str(ARGS.native_root/"src"),str(ARGS.utility_root)]
        import run_comparative_language as base
        from qrkd import comparative_language_train as native
        from run import training_tape
        from tokenizers import Tokenizer
        import torch
        torch.set_num_threads(1)
        tokens,_,_=base.load_lane(ARGS.ledger,"train",Tokenizer.from_file(str(ARGS.tokenizer)),vocab=50257)
        reg=json.loads((ARGS.native_root/"configs/experiments/base002_registration.json").read_bytes())
        cls.base,cls.native,cls.torch=base,native,torch
        cls.batches,cls.tape,_=training_tape(tokens,reg,254)
        assert sha(ARGS.witness)==PINS["suffix_witness.json"]
        cls.expected=json.loads(ARGS.witness.read_bytes())["rows"]

    def test_all_actual_native_fit_windows_build_exact_once(self):
        self.assertEqual(tuple(self.base.digest(x) for x in (self.tape,self.tape[:127],self.tape[127:])),
                         (FULL,PREFIX,SUFFIX))
        check_dose(self.base,self.tape,self.batches,self.expected)
        self.assertEqual(sum(row["pair_occurrences"] for row in self.expected),504)
        self.assertEqual(sum(not row["pair_occurrences"] for row in self.expected),1)
        self.assertEqual(tuple(ARMS),("warm_ordinary_kd","warm_sparse_r1_lambda4"))

    def test_native_empty_b1_at_164_preserves_the_same_owned_batch(self):
        torch=self.torch
        native=self.native
        batch=self.batches[163]
        first=batch[0]
        ids,attention,mask=native.collate([first],50256,torch.device("cpu"))
        self.assertEqual((first.document_id,first.start,first.first_target,first.end),("wikitext2:train:row14803",2753,2880,2881))
        self.assertEqual((sum(w.owned for w in batch),int(mask.sum())),(256,1))
        g=torch.Generator().manual_seed(327)
        hs=torch.randn((1,128,384),generator=g,requires_grad=True)
        ht=torch.randn((1,128,768),generator=g)
        trial=N(family="trig_r1",relation_coefficient=4,scale=1)
        rel,plan=native._semantic_terms(hs,ht,first,trial,{"n_qubits":4},{"huber_delta":1},{})
        self.assertEqual(rel,{})
        self.assertEqual(plan["pairs"],[])
        self.assertEqual(plan["keys"][0]["offset"],2879)
        self.assertEqual(plan["keys"][0]["token_id"],628)
        self.assertEqual(self.base.digest(plan),self.expected[36]["relation_sha256"])
        self.assertEqual(int(attention.sum()),128)
        self.assertFalse(torch.cuda.is_initialized())

    def test_cap_before_precharge_and_after_four_backoffs(self):
        self.assertTrue(capacity(126,129,3))
        self.assertFalse(capacity(127,130,3))
        self.assertTrue(capacity(0,0,0))
        for case in ((126,130,4),(127,131,4),(102,104,1),(128,129,1)):
            with self.assertRaises(ValueError):
                capacity(*case)


class MockedNativeAMP(unittest.TestCase):
    def case(self,with_relation,skip,step=164,mutate=False):
        state=N(count=step-1,version=0,amp=65536.,rng=17,mutation=False)
        feats=N(device="mock-cuda",grad=None)
        student=N(parameters=lambda:iter([feats]))
        teacher=N(parameters=lambda:iter([feats]))
        torch=N(cuda=N(**{k:(lambda *_:1) for k in ("synchronize","memory_allocated","memory_reserved",
            "reset_peak_memory_stats","max_memory_allocated","max_memory_reserved")}))
        signature={"keys":[{"offset":2879,"token_id":628}],"pairs":[],"triples":[]}
        rel={**signature,"raw_losses":{}} if with_relation else None
        signal={"optimizer_step_calls":0,"amp_found_inf":[]}

        @contextmanager
        def watcher(*_):
            yield signal
        def native(*_):
            state.rng+=1
            if skip:
                signal["amp_found_inf"]=[("cuda:0",1.)]
                state.amp/=2
                state.mutation=mutate
            else:
                signal.update(optimizer_step_calls=1,amp_found_inf=[("cuda:0",0.)])
                state.count+=1
                state.version+=1
            return {"optimizer_applied":not skip,"scale_before":65536.,"scale_after":state.amp,"valid_targets":256,
                    "relation":rel}
        observer=N(signature=lambda *_:([state.count]*76,[(state.version,state.mutation)]*76),
                   rng_state=lambda *_:state.rng,restore_rng=lambda a,b,c:setattr(state,"rng",c),
                   rng_hashes=lambda a:a,observe_scaler=watcher)
        command=lambda:observed_step(N(torch=torch,digest=lambda x:"digest" if x==signature else "wrong"),
                   N(train_update=native),observer,teacher,student,None,
                   N(state_dict=lambda:{"scale":state.amp,"backoff_factor":.5}),[],0,
                   {"native_training":{"language":{}},"losses":{}},N(relation_coefficient=4 if with_relation else 0),
                   {"owned_targets":256,"pair_occurrences":0,"relation_sha256":"digest","step":step})
        return command,state

    def test_both_routes_apply_once_even_without_an_active_pair(self):
        for treatment in (False,True):
            cmd,state=self.case(treatment,False)
            val,log=cmd()
            self.assertEqual((state.count,log["optimizer_step_calls"],log["outcome"]),(164,1,"applied"))
            self.assertEqual(val["relation"] is not None,treatment)
            if treatment:
                self.assertEqual(val["relation"]["raw_losses"],{})

    def test_verified_amp_skip_keeps_cursor_and_restores_rng(self):
        for treatment in (False,True):
            cmd,state=self.case(treatment,True,128)
            _,log=cmd()
            self.assertEqual((state.count,state.amp,state.rng),(127,32768.,17))
            self.assertTrue(log["rng_restored_after_skip"])
        cmd,_=self.case(True,True,mutate=True)
        with self.assertRaises(ValueError):
            cmd()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native-root","utility-root","ledger","tokenizer","witness"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    ARGS=p.parse_args()
    unittest.main(argv=[sys.argv[0]])
