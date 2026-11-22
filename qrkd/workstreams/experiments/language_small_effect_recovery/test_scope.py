import copy
import json
from pathlib import Path
import unittest
import subprocess
from scope import CAND, KD, DEV, classify, forecast, journal


class Boundaries(unittest.TestCase):
    def setUp(self):
        roster="139f918c2803b6510c646f822b76e91fe64e1165:workstreams/tensor_networks/language_small_effect_roster/roster.json"
        self.rows=json.loads(subprocess.check_output(["git","show",roster]))["confirmation"][:11]
        self.cells=[dict(seed=p["master_seed"],arm=a,state="sealed",attempts=127,
                         applied=127,skips=0,evaluated_targets=DEV) for p in self.rows for a in p["arm_order"]]
        self.cells[-2].update(state="partial_fit",attempts=97,applied=96,skips=1,evaluated_targets=0,
                              checkpoint={"applied":96,"attempts":97,"skips":1})
        self.cells[-1].update(state="untouched",attempts=0,applied=0,evaluated_targets=0)

    def test_jobs(self):
        suffix=classify(self.rows,self.cells)
        x=forecast(suffix,dict(fit_s_per_arm=50.,score_s_per_arm=6.,setup_s_per_arm=1.))
        self.assertEqual(x["missing_updates"],158)
        self.assertEqual(x["missing_evaluation_targets"],2*DEV)
        self.assertEqual(x["missing_arms"],2)

    def test_no_silent_restart_or_subset(self):
        for variant in ("skip_cap","orphan","cursor","unstarted_charge","missing","order","partial_scored","complete"):
            c=copy.deepcopy(self.cells)
            if variant=="skip_cap": c[-2].update(attempts=100,skips=4)
            if variant=="orphan": c[-2].update(attempts=98)
            if variant=="cursor": c[-2]["checkpoint"]["applied"]=95
            if variant=="unstarted_charge":c[-1]["evaluated_targets"]=1
            if variant=="missing":c.pop()
            if variant=="order":c.reverse()
            if variant=="partial_scored":c[-2]["evaluated_targets"]=5
            if variant=="complete":
                for a in c[-2:]:a.update(state="sealed",attempts=127,applied=127,skips=0,evaluated_targets=DEV)
            with self.subTest(variant=variant),self.assertRaises(ValueError):classify(self.rows,c)

    def test_skip_keeps_scientific_tape(self):
        w=[{"owned_targets":256,"batch_sha256":"batch-0","relation_sha256":"rel-0"}]
        base=dict(logical_step=1,owned_targets=256,batch_sha256="batch-0",reference_relation_sha256="rel-0")
        tr=[dict(base,arm_attempt=1,charged_attempt=10,observation=dict(outcome="amp_skip",optimizer_step_calls=0,
              adam_step_before=0,adam_step_after=0,retry_rng_hashes=["cpu","cuda"],amp_before={"scale":16},
              amp_after={"scale":8})),dict(base,arm_attempt=2,charged_attempt=11,observation=dict(outcome="applied",
              optimizer_step_calls=1,adam_step_before=0,adam_step_after=1))]
        charges=[dict(logical_step=1,expected_owned_targets=256,global_attempt=i) for i in (10,11)]
        self.assertEqual(journal(tr,charges,w),[(0,0,0,0),(0,1,1,256),(1,1,2,512)])
        bad=copy.deepcopy(tr);bad[1]["reference_relation_sha256"]="wrong"
        with self.assertRaises(ValueError):journal(bad,charges,w)


class ExactPeerBoundary(unittest.TestCase):
    def test_original_technical_stop_exact_and_negative_cases(self):
        from hashlib import sha256
        from dispatch import check_public, MASK, FIRST_TERMINAL
        refs=[
          "da055901b54954b5a66f47de5e2359bf87064547:handoff/language-small-effect-v1/peer/audit/C-CONTINUITY-INVENTORY.json",
          "ea38ecd8435030c080581cf1ebfc51ce245a3232:handoff/language-small-effect-v1/peer/device/CONFIRMATION-TERMINAL.json",
        ]
        raw=[subprocess.check_output(["git","show",ref]) for ref in refs]
        self.assertEqual([sha256(x).hexdigest() for x in raw],[MASK,FIRST_TERMINAL])
        masked,original=map(json.loads,raw)
        check_public(masked,original)
        changes=(("original_job","hard_timeout",True),("original_job","native_status","failed"),
                 ("original_counts","sealed_arms",19),("original_counts","owned_fit_targets",667628),
                 ("first","durable_applied_steps",30),("first","unclosed_fit_precharges",1),
                 ("second","never_started",False),("second","remaining_distinct_fit_targets",32975))
        for key,field,value in changes:
            altered=copy.deepcopy(masked)
            if key in ("first","second"):
                section=altered["missing_cell_modes"][int(key=="second")]
            else:
                section=altered[key]
            section[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                check_public(altered,original)

    def test_two_independently_precharged_unrepeated_cursors(self):
        from dispatch import no_repeat_budget,SEED
        class Guard:
            def __init__(self): self.charges=[]
            def update(self,arm,step,owned):
                self.charges.append((arm,step,owned))
                return len(self.charges)
        pure=no_repeat_budget(Guard)()
        kd,aux=f"seed-{SEED}/{KD}",f"seed-{SEED}/{CAND}"
        for i in (1,31,33):
            with self.assertRaises(ValueError): pure.update(kd,i,256)
        self.assertEqual(pure.charges,[])
        self.assertEqual(pure.update(kd,32,256),1)
        with self.assertRaises(ValueError): pure.update(kd,32,256)
        self.assertEqual(pure.update(aux,1,319),2)
        for i in range(33,128): pure.update(kd,i,256)
        for i in range(2,128): pure.update(aux,i,256)
        self.assertEqual(len(pure.charges),223)
        with self.assertRaises(ValueError): pure.update(aux,128,256)


if __name__=="__main__":
    unittest.main(verbosity=2)
